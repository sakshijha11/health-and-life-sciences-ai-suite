"""ADK Workflow: guarded request -> intent -> plan -> HITL -> execute -> report.

One dynamic orchestrator node drives child nodes with `ctx.run_node`. Every
child output is checkpointed in the ADK session, so after a human-in-the-loop
pause the orchestrator re-runs and *replays* finished children instead of
repeating them (LLM calls, run creation and skill steps are never duplicated).
Children therefore own all side effects (audit entries, runs, memory).

Child outputs are small JSON dicts with a `type` key - the API streams them to
the UI as progress events. Pixel data never enters the session.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path
from typing import Any

from google.adk import Context, Event, Workflow
from google.adk.events import RequestInput
from google.adk.workflow import node
from google.genai import types
from pydantic import ValidationError

from . import agents, llm
from .config import SETTINGS
from .executor import RUNS, execute_step, levels, new_run
from .guardrails import SCOPE_HELP
from .memory import WorkflowMemory
from .plan import IntentSpec, PipelinePlan
from .planner import _apply_params, compose, export_spec, parse_plan, planner_request, rule_intent
from .plugins import AUDIT
from .ports import CLASSIFIED, DETECTIONS, INSPECTION, INSTANCES, MEASUREMENTS, REPORT, ImageRef, is_compatible
from .registry import SkillRegistry
from .validator import PlanError, describe, repair, validate

MEMORY = WorkflowMemory()

_RUN_SAVED = re.compile(r"\b(?:run|use|apply|load)\s+(?:the\s+)?(?:saved\s+)?workflow\s+[\"']?([\w\- ]{1,64}?)[\"']?\s*[.!]?$", re.I)
_SAVE = re.compile(r"\bsave\s+(?:this|the|last)?\s*(?:workflow|pipeline|plan)\s+as\s+[\"']?([\w\- ]{1,64}?)[\"']?\s*[.!]?$", re.I)
_REPLAN = re.compile(r"\b(re-?plan|fresh plan|new plan|don'?t use memory)\b", re.I)
_NUCLEAR = re.compile(r"\b(dapi|hoechst|nuc\w*|h3)\b", re.I)
_RANK = {"inspect": 0, "count": 1, "detect": 1, "segment": 2, "classify": 3, "measure": 3, "full_analysis": 4, "calcium": 5}
_BACKEND_WORDS = r"\b(rf-?detr|classical|watershed|geti|otsu|sam|mask ?r-?cnn|star-?dist|backend|model)\b"

# Capability each task needs somewhere in the plan (semantic check on LLM plans).
_TASK_NEEDS: dict[str, list[str]] = {
    "count": [DETECTIONS],
    "detect": [DETECTIONS],
    "segment": [INSTANCES],
    "classify": [CLASSIFIED],
    "measure": [MEASUREMENTS],
    "full_analysis": [CLASSIFIED, MEASUREMENTS],
    "inspect": [INSPECTION],
    "calcium": [REPORT],
}
_TASK_SKILL = {"calcium": "calcium-traces"}  # tasks only one skill can deliver


def _sid(ctx: Context) -> str:
    return ctx._invocation_context.session.id  # noqa: SLF001 - ADK exposes no public accessor on Context


def _text(content: Any) -> str:
    if isinstance(content, types.Content):
        return "".join(p.text or "" for p in content.parts or [] if p.text)
    return str(content or "")


def _producers(registry: SkillRegistry, need: str) -> list[str]:
    return [s.name for s in registry.available() if any(is_compatible(t, [need]) for t in s.outputs.values())]


def intent_errors(plan: PipelinePlan, intent: IntentSpec, registry: SkillRegistry) -> list[str]:
    """Does the plan actually deliver what the user asked for?"""
    skills = {n.skill for n in plan.nodes}
    if intent.monolithic and "geti-hci-dag" in registry.skills:
        return [] if "geti-hci-dag" in skills else ["user asked for the standard Geti HCI pipeline: use the single geti-hci-dag skill"]
    errs = []
    if intent.skip_measurements and "morphology-measure" in skills:
        errs.append("user asked to skip shape measurements: remove morphology-measure")
    produced = [t for n in plan.nodes if n.skill in registry.skills for t in registry.get(n.skill).outputs.values()]
    if intent.task in _TASK_SKILL and _TASK_SKILL[intent.task] not in skills:
        errs.append(f"task '{intent.task}' needs the {_TASK_SKILL[intent.task]} skill (input: the uploaded image)")
    if intent.task == "calcium" and skills & {"cell-detection", "cell-segmentation", "stardist-segmentation", "results-report"}:
        errs.append("calcium analysis is reader -> calcium-traces only (it writes its own report): remove the other steps")
    if intent.detection_backend == "stardist" and intent.task not in ("inspect", "calcium") and "stardist-segmentation" not in skills:
        errs.append("user asked for StarDist: use stardist-segmentation (it replaces cell-detection + cell-segmentation)")
    if intent.detection_backend != "stardist" and "stardist-segmentation" in skills:
        errs.append("user did not ask for StarDist: use cell-detection + cell-segmentation instead of stardist-segmentation")
    for need in _TASK_NEEDS.get(intent.task, []):
        if not any(is_compatible(t, [need]) for t in produced):
            errs.append(
                f"task '{intent.task}' needs a step producing {need}: add one of {_producers(registry, need)} with its inputs wired"
            )
    if intent.task != "inspect" and REPORT not in produced:
        errs.append("analysis plans must end with results-report")
    return errs


def suggest_mapping(info: dict[str, Any]) -> dict[str, Any]:
    names = info.get("channel_names") or []
    nuc = next((i for i, n in enumerate(names) if _NUCLEAR.search(n)), 0)
    others = [i for i in range(info.get("channels", 1)) if i != nuc][:2]
    chans = [*others, nuc] if len(others) == 2 else [nuc, nuc, nuc]
    return {"strategy": "rgb", "channels": chans}


def check_mapping(resp: Any, info: dict[str, Any]) -> dict[str, Any] | None:
    """Validate a user-supplied channel mapping from the HITL prompt."""
    m = resp.get("channel_mapping") if isinstance(resp, dict) else None
    if not isinstance(m, dict) or m.get("strategy") not in ("rgb", "grayscale", "auto"):
        return None
    if m["strategy"] == "auto":
        return {"strategy": "auto"}
    chans = m.get("channels")
    n, names = int(info.get("channels", 0)), info.get("channel_names") or []
    if not isinstance(chans, list) or not 1 <= len(chans) <= 3:
        return None
    out: list[int] = []
    for c in chans:
        if isinstance(c, int) and not isinstance(c, bool) and 0 <= c < n:
            out.append(c)
        elif isinstance(c, str) and c in names:
            out.append(names.index(c))
        else:
            return None
    if m["strategy"] == "rgb":
        out += [out[-1]] * (3 - len(out))
    return {"strategy": m["strategy"], "channels": out[:1] if m["strategy"] == "grayscale" else out}


def _mapping_grounded(m: Any, low: str, names: list[str]) -> bool:
    """An LLM-extracted channel mapping is kept only if the user asked for a mapping and named every channel.

    "how many CD3+ cells" names a marker to classify by, not the channels the detector should see.
    """
    if not isinstance(m, dict) or not re.search(r"\b(channels?|map\w*|composite|as (?:red|green|blue))\b", low):
        return False
    chans = m.get("channels") or []
    for c in chans:
        if isinstance(c, bool):
            return False
        if isinstance(c, int) or (isinstance(c, str) and c.isdigit()):
            if not (0 <= int(c) < max(1, len(names))) or not re.search(rf"\b{int(c)}\b", low):
                return False
        elif not (isinstance(c, str) and c.lower() in names
                  and re.search(rf"(?<![\w-]){re.escape(c.lower())}(?![\w-])", low)):
            return False
    return bool(chans) or m.get("strategy") == "auto"


def build_workflow(registry: SkillRegistry) -> Workflow:
    intent_ag = agents.intent_agent()
    planner_ag = agents.planner_agent(registry)
    reporter_ag = agents.reporter_agent()

    # ------------------------------------------------------------------ intent
    @node(rerun_on_resume=True)
    async def understand(ctx: Context, node_input: dict[str, Any]):
        text, image = node_input["text"], node_input.get("image")
        rules = rule_intent(text)
        intent, note = rules, "rules mode"
        if llm.enabled():
            try:
                out = await ctx.run_node(intent_ag, agents.intent_request(text, image))
                data = llm.extract_json(str(out or ""))
                data = {k: v for k, v in data.items() if k in IntentSpec.model_fields and k != "source"}
                intent, note = IntentSpec(**data, source="llm"), "llm"
                # grounding: facts the user did not state are dropped, explicit ones from the text win
                low = export_spec(text)[1].lower()
                names = [n.lower() for n in ((image or {}).get("info", {}).get("channel_names") or [])]
                if not _mapping_grounded(intent.channel_mapping, low, names):
                    intent.channel_mapping = None
                if not re.search(_BACKEND_WORDS, low):
                    intent.detection_backend = None
                elif rules.detection_backend:  # a backend the user named is a fact of the text, not an LLM guess
                    intent.detection_backend = rules.detection_backend
                elif intent.detection_backend == "stardist" and not re.search(r"star-?dist", low):
                    intent.detection_backend = None  # e.g. "segment with SAM" must not become StarDist
                if rules.channel_mapping:
                    intent.channel_mapping = rules.channel_mapping
                # open-model backends (micro-sam, ResNet) are named words in the text: rules only
                intent.segmentation_backend = rules.segmentation_backend
                intent.classification_backend = rules.classification_backend
                # export filters come from the explicit "export ..." clause only (grounded in the text)
                intent.export = rules.export
                # the one-step DAG is only used when the user names it explicitly
                intent.monolithic = rules.monolithic
                intent.skip_measurements = rules.skip_measurements
                # a capability the user named explicitly is never dropped by the LLM
                if rules.task != "full_analysis" and _RANK.get(rules.task, 0) > _RANK.get(intent.task, 0):
                    intent.task = rules.task
                if rules.task == "full_analysis" and intent.task in ("classify", "measure", "segment"):
                    intent.task = "full_analysis"
                if intent.task == "full_analysis" and rules.skip_measurements:
                    intent.task = "classify"
                if rules.wants_measurements or intent.task == "full_analysis":
                    intent.wants_measurements = True
                if rules.skip_measurements:
                    intent.wants_measurements = False
            except (llm.LlmError, ValidationError, TypeError, ValueError) as exc:
                note = f"llm intent failed ({type(exc).__name__}); used rules"
        AUDIT.write(_sid(ctx), "intent", intent=intent.model_dump(), note=note)
        return {"type": "intent", "intent": intent.model_dump(), "note": note}

    # -------------------------------------------------------------------- plan
    @node(rerun_on_resume=True)
    async def make_plan(ctx: Context, node_input: dict[str, Any]):
        text, image = node_input["text"], node_input["image"]
        intent = IntentSpec(**node_input["intent"])
        fmt = image["format"]
        if fmt == "video" and intent.task not in ("calcium", "out_of_scope"):
            # a video is analysed as a fluorescence time-lapse: calcium-traces is the only skill that reads it
            intent.task = "calcium"
        if intent.task == "calcium" and int(image["info"].get("timepoints") or 1) < 2:
            return {"type": "plan_error", "error": "Calcium trace analysis needs a time-lapse (multi-frame TIFF / OME-TIFF with a T axis, or an MP4 / AVI video); "
                    f"this {fmt} image has a single time point."}
        attempts: list[dict[str, Any]] = []
        plan: PipelinePlan | None = None
        suggested: list[dict[str, Any]] = []

        def finalise(p: PipelinePlan) -> tuple[PipelinePlan, list[str]]:
            if p.source == "llm":
                squashed = re.sub(r"[\s_-]", "", text.lower())
                # numeric tuning values (thresholds, sizes, max_side) must come from the user, not the LLM
                user_nums = bool(re.search(r"\d", re.sub(r"\b(?:cd|ki)-?\d+\w*", "", text.lower())))
                for n in p.nodes:
                    props = registry.get(n.skill).params_schema.get("properties", {}) if n.skill in registry.skills else {}
                    for k in list(n.params):
                        sch = props.get(k, {})
                        numeric = sch.get("type") in ("number", "integer") or (
                            sch.get("type") == "object" and (sch.get("additionalProperties") or {}).get("type") == "number")
                        word = k.split("_")[0].rstrip("s")
                        if numeric and not user_nums and not (len(word) >= 3 and re.search(rf"\b{word}", text.lower())):
                            n.params.pop(k)
                    for k in [k for k, v in n.params.items() if k in props and props[k].get("default", object()) == v]:
                        n.params.pop(k)
                    if n.skill.endswith("-reader") and not re.search(r"\b(level|resolution|pyramid|series)\b", text.lower()):
                        for k in ("level", "series"):
                            n.params.pop(k, None)
                    # backend choice is the user's (or auto's) call, not the LLM's
                    for bk in ("backend", "roi_backend"):
                        b = n.params.get(bk)
                        if isinstance(b, str) and re.sub(r"[\s_-]", "", b.lower()) not in squashed:
                            n.params.pop(bk)
                    # "how many CD3+ cells?" asks about one marker but still needs the full panel to phenotype
                    if n.skill == "cell-classification" and "markers" in n.params and not re.search(
                            r"\b(?:only|just|restrict\w*|limit\w*)\b[^.;]{0,40}\bmarkers?\b|\bmarkers?\b[^.;]{0,40}\bonly\b",
                            export_spec(text)[1].lower()):
                        n.params.pop("markers")
            if p.source != "manual":  # export filters belong to this request, not to a recalled/LLM plan
                for n in p.nodes:
                    for k in [k for k in n.params if k.startswith("export_")]:
                        n.params.pop(k)
            own = {"calcium": "calcium-traces", "inspect": "image-inspect"}.get(intent.task)
            if p.source == "llm" and own and any(n.skill == own for n in p.nodes):
                # calcium-traces / image-inspect are their own deliverable: extra analysis steps are not wanted
                keep = {n.id for n in p.nodes if n.skill == own or (
                    n.skill in registry.skills and registry.get(n.skill).category == "reader")}
                p.nodes = [n for n in p.nodes if n.id in keep]
                p.outputs = [o for o in p.outputs if o.split(".")[0] in keep]
            p = repair(p, registry, fmt)
            _apply_params(p, intent)
            if not intent.channel_mapping:
                # channels are the user's call: LLM/template choices become the HITL suggestion
                for n in p.nodes:
                    m = n.params.pop("channel_mapping", None)
                    ok = check_mapping({"channel_mapping": m}, image["info"]) if m else None
                    nuc = [i for i, nm in enumerate(image["info"].get("channel_names") or []) if _NUCLEAR.search(nm)]
                    # detection needs the nuclear stain: a marker-only suggestion would find only marker+ cells
                    if ok and (not nuc or ok.get("strategy") == "auto" or set(ok.get("channels", [])) & set(nuc)):
                        suggested.append(m)
            return p, validate(p, registry, fmt) + intent_errors(p, intent, registry)

        saved = node_input.get("saved")
        if saved:
            p = MEMORY.load(saved)
            if p is None:
                return {"type": "plan_error", "error": f"No saved workflow named '{saved}'."}
            plan, errs = finalise(p)
            if errs:
                return {"type": "plan_error", "error": f"Saved workflow '{saved}' is invalid: {'; '.join(errs[:5])}"}
        if plan is None and not node_input.get("fresh"):
            p = MEMORY.recall(intent, fmt)
            if p is not None:
                try:
                    cand, errs = finalise(p)
                    if not errs:
                        plan = cand
                        attempts.append({"source": "memory", "errors": []})
                except PlanError:
                    pass
        if plan is None and llm.enabled() and fmt != "video":  # one possible plan for video: no LLM round needed
            errors: list[str] = []
            must = sorted({s for need in ([] if intent.monolithic else _TASK_NEEDS.get(intent.task, []))
                           for s in _producers(registry, need)})
            if intent.task in _TASK_SKILL:
                must = [_TASK_SKILL[intent.task]]
            elif intent.detection_backend == "stardist" and must:
                must = sorted((set(must) - {"cell-detection", "cell-segmentation"}) | {"stardist-segmentation"})
            try:  # rules draft: the LLM confirms/edits it instead of writing a plan from scratch
                draft = [n.skill for n in compose(intent, registry, fmt).nodes]
            except (ValueError, KeyError, PlanError):
                draft = None
            for i in range(SETTINGS.planner_max_attempts):
                req = planner_request(text, intent, fmt, image["info"], errors, draft)
                if must and not errors:
                    req += f"\n\nThis task requires these skills in the plan (plus their upstream steps and results-report): {must}"
                try:
                    out = await ctx.run_node(planner_ag, req, run_id=f"attempt_{i + 1}")
                    cand, errors = finalise(parse_plan(llm.extract_json(str(out or ""))))
                except (llm.LlmError, ValidationError, PlanError, TypeError, ValueError) as exc:
                    errors = exc.errors if isinstance(exc, PlanError) else [f"{type(exc).__name__}: {str(exc)[:300]}"]
                attempts.append({"source": "llm", "attempt": i + 1, "errors": errors[:10]})
                if not errors:
                    plan = cand
                    break
        if plan is None:
            plan, errs = finalise(compose(intent, registry, fmt))
            attempts.append({"source": "rules", "errors": errs})
            if errs:
                return {"type": "plan_error", "error": "; ".join(errs[:5])}
        AUDIT.write(_sid(ctx), "plan", plan=plan.model_dump(), attempts=attempts)
        return {"type": "plan", "plan": plan.model_dump(), "graph": describe(plan), "attempts": attempts,
                "suggested_mapping": suggested[-1] if suggested else None}

    # --------------------------------------------------------------- HITL ask
    @node(rerun_on_resume=False)
    async def ask_user(ctx: Context, node_input: dict[str, Any]):
        yield RequestInput(
            interrupt_id=node_input["interrupt_id"], message=node_input["message"], payload=node_input["payload"]
        )

    # -------------------------------------------------------------- execution
    @node
    async def start_run(ctx: Context, node_input: dict[str, Any]):
        image = node_input["image"]
        plan = PipelinePlan(**node_input["plan"])
        state = new_run(plan, registry, ImageRef(path=Path(image["path"]), format=image["format"]))
        AUDIT.write(_sid(ctx), "pipeline_start", run_id=state.run_id, plan_id=plan.plan_id)
        return {"type": "run_started", "run_id": state.run_id, "levels": levels(plan)}

    @node
    async def step(ctx: Context, node_input: dict[str, Any]):
        state = RUNS.get(node_input["run_id"])
        rec = await asyncio.to_thread(execute_step, state, node_input["node_id"])
        AUDIT.write(
            _sid(ctx), "step", run_id=state.run_id, node=rec.node_id, skill=rec.executed_skill or rec.skill,
            status=rec.status, duration_s=rec.duration_s, cpu_percent=rec.cpu_percent, notes=rec.notes, error=rec.error,
        )
        return {"type": "step", "run_id": state.run_id, **rec.as_dict()}

    @node
    async def finish_run(ctx: Context, node_input: dict[str, Any]):
        state = RUNS.get(node_input["run_id"])
        state.duration_s = time.time() - state.started
        summary = state.summary()
        files: dict[str, str] = {}
        for ref in state.plan.outputs:
            art = state.artifacts.get(ref)
            if art is not None and getattr(art, "out_dir", None):
                rel = Path(art.out_dir).resolve().relative_to(state.run_dir.resolve())
                files.update({k: str(rel / v) for k, v in art.files.items()})
        summary["files"] = files
        if state.status in ("ok", "fallback") and not node_input.get("defer_memory"):
            MEMORY.remember(IntentSpec(**node_input["intent"]), state.image_ref.format, state.plan, state.duration_s)
        AUDIT.write(_sid(ctx), "pipeline_end", run_id=state.run_id, status=state.status, duration_s=round(state.duration_s, 3))
        RUNS.drop(state.run_id)  # outputs are on disk; free in-memory masks/arrays
        return {"type": "run", **summary}

    @node(rerun_on_resume=True)
    async def narrate(ctx: Context, node_input: dict[str, Any]):
        summary = node_input
        text, source = agents.template_report(summary), "template"
        # metadata-only answers are facts from the file: an LLM paraphrase adds nothing and can invent claims
        analysed = any(d.get("type") == "Report" for d in summary.get("deliverables", {}).values())
        if llm.enabled() and analysed:
            slim = {k: summary[k] for k in ("status", "duration_s", "deliverables") if k in summary}
            slim["steps"] = [
                {k: s.get(k) for k in ("node_id", "skill", "executed_skill", "status", "notes", "error")}
                for s in summary.get("steps", [])
            ]
            try:
                out = str(await ctx.run_node(reporter_ag, json.dumps(slim, default=str)[:12000]) or "").strip()
                out = re.sub(r"<think>.*?</think>", "", out, flags=re.S).strip()
                if out:
                    text, source = out, "llm"
                    exact = agents.measured_lines(summary)
                    if exact:
                        text += "\n\nMeasured values (exact): " + " ".join(exact)
                    checks = [q for q in agents.quality_lines(summary) if q not in text]
                    if checks:
                        text += "\n\n" + "\n".join(checks)
            except Exception as exc:  # noqa: BLE001 - narrative is best effort
                AUDIT.write(_sid(ctx), "llm_error", agent="reporter_agent", error=str(exc)[:200])
        text = f"{text}\n\nResearch use only. Not for clinical diagnosis."
        return {"type": "narrative", "text": text, "source": source}

    # ---------------------------------------------------- results review (HITL 3)
    @node
    async def present(ctx: Context, node_input: dict[str, Any]):
        # a child output, so it is streamed once and replayed (not re-sent) when the review prompt resumes
        return node_input

    @node
    async def accept_run(ctx: Context, node_input: dict[str, Any]):
        if node_input["status"] in ("ok", "fallback"):
            MEMORY.remember(IntentSpec(**node_input["intent"]), node_input["format"], PipelinePlan(**node_input["plan"]),
                            node_input["duration_s"])
        AUDIT.write(_sid(ctx), "review", run_id=node_input["run_id"], accepted=True)
        return {"type": "review", "accepted": True}

    @node
    async def screen_feedback(ctx: Context, node_input: dict[str, Any]):
        # HITL answers bypass the user-message guardrail plugin: screen the free text here
        from .guardrails import check_input

        dec = await asyncio.to_thread(check_input, f"{node_input['request']}. {node_input['feedback']}")
        AUDIT.write(_sid(ctx), "review", run_id=node_input["run_id"], accepted=False,
                    feedback=node_input["feedback"][:300], allowed=dec.allowed, category=dec.category)
        return {"type": "review", "accepted": False, "allowed": dec.allowed, "message": dec.message}

    # ------------------------------------------------------------ orchestrator
    @node(rerun_on_resume=True)
    async def orchestrate(ctx: Context, node_input: Any):
        text = _text(node_input).strip()
        image = ctx.state.get("image")

        m = _SAVE.search(text)
        if m:
            last = ctx.state.get("last_plan")
            if not last:
                yield Event(output={"type": "final", "status": "noop"}, message="There is no completed plan to save yet.")
                return
            try:
                MEMORY.save(m.group(1), PipelinePlan(**last), description=last.get("description", ""))
            except ValueError as exc:
                yield Event(output={"type": "final", "status": "noop"}, message=f"Could not save the workflow: {exc}.")
                return
            yield Event(output={"type": "final", "status": "saved", "name": m.group(1)}, message=f"Saved the last workflow as '{m.group(1)}'.")
            return

        original, fresh = text, bool(_REPLAN.search(text))
        review = bool(ctx.state.get("review_results"))
        rounds = max(0, SETTINGS.review_max_rounds) if review else 0
        for rnd in range(rounds + 1):
            sfx = f"_r{rnd}" if rnd else ""  # explicit run ids must be unique per review round
            it = await ctx.run_node(understand, {"text": text, "image": image})
            intent = IntentSpec(**it["intent"])
            saved = (_RUN_SAVED.search(text) or [None, None])[1] if rnd == 0 else None
            if intent.task == "out_of_scope" and not saved:
                yield Event(output={"type": "final", "status": "out_of_scope"}, message=SCOPE_HELP)
                return
            if not image:
                yield Event(output={"type": "final", "status": "need_image"},
                            message="Please upload an image first (OME-Zarr, OME-TIFF, TIFF, DICOM, PNG or JPEG).")
                return

            planned = await ctx.run_node(
                make_plan, {"text": text, "intent": it["intent"], "image": image, "saved": saved, "fresh": fresh}
            )
            if planned["type"] == "plan_error":
                yield Event(output={"type": "final", "status": "plan_error"}, message=planned["error"])
                return
            plan = PipelinePlan(**planned["plan"])

            # HITL 1: channel mapping for >3-channel images (ITEP-96802)
            info = image.get("info", {})
            mapped = [n for n in plan.nodes if n.skill in ("opencv-preprocess", "geti-hci-dag")]
            if mapped and info.get("channels", 0) > 3 and not any(n.params.get("channel_mapping") for n in mapped):
                suggestion = check_mapping({"channel_mapping": planned.get("suggested_mapping")}, info) or suggest_mapping(info)
                resp = await ctx.run_node(
                    ask_user,
                    {
                        "interrupt_id": f"channels-{plan.plan_id}",
                        "message": f"This image has {info['channels']} channels. Which 1-3 channels should the models see?",
                        "payload": {"kind": "channel_mapping", "channel_names": info.get("channel_names", []), "suggestion": suggestion},
                    },
                    run_id=f"channels{sfx}",
                )
                mapping = check_mapping(resp, info) or suggestion
                for n in mapped:
                    n.params["channel_mapping"] = mapping

            # HITL 2: plan approval (default on in the UI)
            if ctx.state.get("require_approval"):
                resp = await ctx.run_node(
                    ask_user,
                    {
                        "interrupt_id": f"approve-{plan.plan_id}",
                        "message": f"Run this {len(plan.nodes)}-step pipeline?",
                        "payload": {"kind": "approval", "graph": describe(plan)},
                    },
                    run_id=f"approval{sfx}",
                )
                if not (isinstance(resp, dict) and resp.get("approved") is True):
                    yield Event(output={"type": "final", "status": "cancelled"}, message="Cancelled - the pipeline was not run.")
                    return

            started = await ctx.run_node(start_run, {"plan": plan.model_dump(), "image": image})
            rid = started["run_id"]
            for lvl in started["levels"]:
                await asyncio.gather(
                    *[ctx.run_node(step, {"run_id": rid, "node_id": nid}, run_id=f"s{sfx}_{nid}", use_sub_branch=True)
                      for nid in lvl]
                )
            ask = rnd < rounds
            summary = await ctx.run_node(finish_run, {"run_id": rid, "intent": it["intent"], "defer_memory": ask})
            story = await ctx.run_node(narrate, summary)
            ctx.state["last_plan"] = plan.model_dump()
            ctx.state["last_run_id"] = rid
            final = {"type": "final", "status": summary["status"], "run_id": rid, "files": summary["files"],
                     "deliverables": summary["deliverables"]}
            if not ask:
                yield Event(output=final, message=story["text"])
                return

            # HITL 3: are the results acceptable? "no" + feedback -> re-plan (ITEP-96812)
            await ctx.run_node(present, {**final, "message": story["text"]}, run_id=f"present{sfx}")
            resp = await ctx.run_node(
                ask_user,
                {
                    "interrupt_id": f"review-{plan.plan_id}",
                    "message": "Are these results acceptable? If not, say what to change and I will re-plan and run again.",
                    "payload": {"kind": "review", "run_id": rid, "rounds_left": rounds - rnd},
                },
                run_id=f"review{sfx}",
            )
            accepted = not isinstance(resp, dict) or resp.get("accepted") is not False
            if accepted:
                await ctx.run_node(accept_run, {"status": summary["status"], "intent": it["intent"], "format": image["format"],
                                                "plan": plan.model_dump(), "duration_s": summary["duration_s"], "run_id": rid},
                                   run_id=f"accept{sfx}")
                yield Event(output={"type": "final", "status": "accepted", "run_id": rid},
                            message="Thanks - results accepted. This workflow will be reused for similar requests.")
                return
            feedback = re.sub(r"\s+", " ", str(resp.get("feedback") or "")).strip()[:500]
            if not feedback:
                yield Event(output={"type": "final", "status": "rejected", "run_id": rid},
                            message="Results not accepted. Send a new request describing what you need.")
                return
            chk = await ctx.run_node(screen_feedback, {"feedback": feedback, "request": original, "run_id": rid},
                                     run_id=f"screen{sfx}")
            if not chk["allowed"]:
                yield Event(output={"type": "final", "status": "blocked"}, message=chk["message"])
                return
            # feedback refines the original request; never reuse the rejected (remembered) plan
            text, fresh = f"{original}. Change requested after review: {feedback}", True

    return Workflow(name="microscopy_workflow", edges=[("START", orchestrate)])
