"""Intent understanding + pipeline planning.

Two planners share one contract (`PipelinePlan`) and one validator:
* LLM planner (ADK agent, see `agents.py`) — free-form, uses the skill catalog.
* Rule planner (`compose`) — deterministic goal -> backward-chaining composer.
  It is the fallback when no LLM is reachable or the LLM plan stays invalid
  after the reflect-and-retry budget.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .plan import INPUT_REF, IntentSpec, PipelinePlan, PlanNode
from .registry import SkillRegistry
from .validator import repair

# --------------------------------------------------------------------------- #
# Rule-based intent
# --------------------------------------------------------------------------- #
_KW = {
    "inspect": r"\b(inspect|metadata|dimensions?|dtype|bit[- ]?depth|how many channels|channel names?|what(?:'s| is) in|"
               r"describe|info(?:rmation)?|properties|resolution|pixel size|image size|file format|"
               r"instrument|microscope|objective|scanner|wavelengths?|modality|acquisition|acquired|dicom|header)\b",
    "count": r"\b(count|how many|number of|enumerate)\b",
    "detect": r"\b(detect|find|locate|bounding box(?:es)?|boxes)\b",
    "segment": r"\b(segment\w*|masks?|outlines?|contours?|boundar\w*|delineat\w*)\b",
    "classify": r"\b(classif\w*|phenotyp\w*|categori[sz]\w*|cell types?|types? of cells?|label each|elongated|spindle\w*|"
                r"[tb][- ]cells?|macrophages?|lymphocytes?|proliferating)\b|\bcd\d+\s*(?:\+|-?positive)",
    "measure": r"\b(measur\w*|morpholog\w*|areas?|sizes?|shapes?|perimeter|eccentricity|circularity|intensit\w*|features?)\b",
    "full": r"\b(full|complete|end[- ]to[- ]end|everything|whole pipeline|hci|high[- ]content|analy[sz]\w*|quantif\w*|profil\w*)\b",
    "calcium": r"\b(calcium|ca2\+|gcamp\w*|fluo-?[48]|time[- ]?lapse|traces?|df/f|dff|waveforms?|transients?|spik\w*|firing|fire|"
               r"oscillat\w*|synchron\w*)(?!\w)",
}
_MONOLITHIC = r"\b(geti\s+hci|hci\s+dag|standard\s+(hci\s+)?pipeline|full\s+dag|monolith\w*)\b"
_STRONG_MEASURE = r"\b(measur\w*|morpholog\w*|areas?|perimeter|eccentricity|circularity|cells?|nucle\w*)\b"
_DESCRIBE = r"\b(describe|what do you see|look like|summari[sz]e the image|what(?:'s| is) in (?:this|the) image)\b"
_DOMAIN = r"\b(cells?|nucle\w*|tissue|microscop\w*|image|slide|channels?|fluoresc\w*|ome|zarr|tiff?|stain\w*|organoid|well|plate|imaging)\b"
_BACKEND = r"\b(rf-?detr|classical|watershed|geti|star-?dist)\b"
_SEG_BACKEND = r"\b(micro-?sam|sam|segment[- ]anything)\b"
_CLS_BACKEND = r"\b(res-?net(?:-?18)?|blood-?mnist|blood[- ](?:smears?|films?|cells?)|white blood cells?|leukocytes?|wbcs?)\b"
_MARKER = re.compile(r"^(?=.*[A-Z0-9])[A-Za-z0-9][A-Za-z0-9\-+]*$")
_CHAN_LIST = re.compile(r"\bchannels?\s*[:=]?\s*((?:[\w\-+]+\s*(?:,|and|\s)\s*){0,2}[\w\-+]+)", re.I)


def _channels_from_text(text: str) -> dict[str, Any] | None:
    m = _CHAN_LIST.search(text)
    if not m:
        return None
    raw = [t for t in re.split(r"\s*(?:,|\band\b|\s)\s*", m.group(1)) if t]
    stop = {"to", "as", "for", "the", "a", "an", "in", "of", "with", "rgb", "and", "only", "please"}
    toks = [t for t in raw if t.lower() not in stop][:3]
    if not toks or (len(toks) == 1 and not toks[0].isdigit()):
        return None
    # marker names look like DAPI, CD20, Ki-67: digits or an upper-case letter
    if not all(t.isdigit() or _MARKER.match(t) for t in toks):
        return None
    chans: list[int | str] = [int(t) if t.isdigit() else t for t in toks]
    if len(chans) == 1:
        return {"strategy": "grayscale", "channels": chans}
    while len(chans) < 3:
        chans.append(chans[-1])
    return {"strategy": "rgb", "channels": chans}


_EXPORT = re.compile(r"\bexport(?:ing|s)?\b[^.;?!]*", re.I)
_EXPORT_CLASS = re.compile(
    r"\b(?:(regulatory|cytotoxic|helper)\s+)?(t|b|dendritic|epithelial|endothelial|stromal|immune|small)[- ]cells?\b"
    r"|\b(macrophage|lymphocyte|myeloid|structural|proliferating|elongated|cluster|marker[- ]negative)s?\b", re.I)
_EXPORT_MARKER = re.compile(r"(?<![\w-])([A-Z][A-Za-z0-9\-+]*[A-Z0-9][A-Za-z0-9\-+]*)(?![\w-])")
_EXPORT_NOT_MARKER = {"COCO", "GETI", "CSV", "OME", "TIFF", "TIF", "JSON", "ZIP", "PNG", "RGB", "AND", "ONLY", "HCI"}
_EXPORT_ATTR = {"lineage": r"lineages?", "positive_markers": r"(?:positive\s+)?markers?", "states": r"states?",
                "ambiguous": r"ambigu\w*", "score": r"scores?|confidences?",
                "measurements": r"measurements?|morpholog\w*|features?|areas?|intensit\w*"}


def export_spec(text: str) -> tuple[dict[str, list[Any]] | None, str]:
    """Dataset-export filter from an explicit "export ..." clause (ITEP-96791/96792).

    "export only T cells and macrophages with channels DAPI and CD3, include lineage and measurements"
    -> {"classes": ["t cell", "macrophage"], "channels": ["DAPI", "CD3"], "attributes": ["lineage", "measurements"]}
    Returns the spec and the text without the clause (export channels are not the models' channel mapping).
    """
    m = _EXPORT.search(text)
    if not m:
        return None, text
    clause = m.group(0)
    classes: list[str] = []
    for c in _EXPORT_CLASS.finditer(clause):
        name = (f"{c.group(1) + ' ' if c.group(1) else ''}{c.group(2)} cell" if c.group(2) else c.group(3)).lower()
        name = name.replace("marker negative", "marker-negative")
        if name not in classes:
            classes.append(name)
    chans: list[Any] = []
    num = re.search(r"\bchannels?\s+((?:\d+\s*(?:,|and|\s)\s*)*\d+)\b", clause, re.I)
    if num:
        chans += [int(d) for d in re.findall(r"\d+", num.group(1))]
    for tok in _EXPORT_MARKER.findall(clause):
        if tok.upper() not in _EXPORT_NOT_MARKER and tok not in chans:
            chans.append(tok)
    attrs = [k for k, pat in _EXPORT_ATTR.items()
             if re.search(rf"\b(?:with|include|including|plus|and|add)\b[^.;]*\b(?:{pat})\b", clause, re.I)]
    spec = {k: v for k, v in (("classes", classes), ("channels", chans), ("attributes", attrs)) if v}
    return (spec or None), (text[: m.start()] + text[m.end():])


_NEGATION = re.compile(
    r"\b(?:skip(?:ping)?|without|exclude|excluding|omit(?:ting)?|no need (?:for|to)|"
    r"(?:don'?t|do not)\s+(?:measure|compute|calculate|include|run|do|need|want))\b[^,.;]*",
    re.I,
)


def rule_intent(text: str) -> IntentSpec:
    export, text_wo_export = export_spec(text)
    t = text.lower()
    negated = " ".join(m.group(0) for m in _NEGATION.finditer(t))
    t = _NEGATION.sub(" ", t)
    skip_measure = bool(re.search(_KW["measure"], negated))
    hits = {k: bool(re.search(p, t)) for k, p in _KW.items()}
    domain = bool(re.search(_DOMAIN, t))
    backend = re.search(_BACKEND, t)
    det_backend = None
    if backend:
        b = backend.group(1).replace("-", "")
        det_backend = {"rfdetr": "rfdetr", "classical": "classical", "watershed": "classical", "geti": "geti",
                       "stardist": "stardist"}[b]
    monolithic = bool(re.search(_MONOLITHIC, t))
    task_hits = [k for k in ("full", "classify", "measure", "segment", "detect", "count") if hits[k]]
    if not domain and not task_hits and not hits["inspect"] and not hits["calcium"]:
        return IntentSpec(task="out_of_scope", confidence=0.7, reason="no microscopy analysis request found")
    # "what is the size and bit depth of this image?" is metadata, not cell morphology
    metadata_only = hits["inspect"] and set(task_hits) <= {"measure"} and not re.search(_STRONG_MEASURE, t)
    if hits["calcium"]:
        task = "calcium"
    elif metadata_only:
        task = "inspect"
    elif monolithic or (hits["full"] and not skip_measure) or (hits["classify"] and hits["measure"]):
        task = "full_analysis"
    elif hits["classify"]:
        task = "classify"
    elif hits["measure"]:
        task = "measure"
    elif hits["segment"]:
        task = "segment"
    elif hits["count"]:
        task = "count"
    elif hits["detect"]:
        task = "detect"
    elif hits["inspect"]:
        task = "inspect"
    else:
        task = "count" if "cell" in t else "inspect"
    return IntentSpec(
        task=task,
        wants_measurements=(hits["measure"] or task == "full_analysis") and task != "calcium",
        monolithic=monolithic,
        skip_measurements=skip_measure,
        channel_mapping=_channels_from_text(text_wo_export),
        detection_backend=det_backend,
        segmentation_backend="microsam" if re.search(_SEG_BACKEND, t) else None,
        classification_backend="resnet" if re.search(_CLS_BACKEND, t) else None,
        describe_image=bool(re.search(_DESCRIBE, t)),
        export=export,
        confidence=0.6 if task_hits or hits["inspect"] or hits["calcium"] else 0.4,
        reason="keyword rules",
        source="rules",
    )


# --------------------------------------------------------------------------- #
# Rule planner (goal skills + backward chaining)
# --------------------------------------------------------------------------- #
_NODE_ID = {"cell-detection": "detect", "cell-segmentation": "segment", "cell-classification": "classify",
            "morphology-measure": "measure", "results-report": "report", "image-inspect": "inspect",
            "calcium-traces": "calcium", "stardist-segmentation": "stardist", "opencv-preprocess": "preprocess"}

GOALS: dict[str, list[str]] = {
    "count": ["cell-detection", "results-report"],
    "detect": ["cell-detection", "results-report"],
    "segment": ["cell-segmentation", "results-report"],
    "classify": ["cell-classification", "results-report"],
    "measure": ["cell-segmentation", "morphology-measure", "results-report"],
    "full_analysis": ["cell-classification", "morphology-measure", "results-report"],
    "inspect": ["image-inspect"],
    "calcium": ["calcium-traces"],
}


def _apply_params(plan: PipelinePlan, intent: IntentSpec, tile_size: int | None = None) -> None:
    for n in plan.nodes:
        if n.skill == "opencv-preprocess":
            if intent.channel_mapping:
                n.params["channel_mapping"] = intent.channel_mapping
            if tile_size is not None:
                n.params["tile_size"] = tile_size
        elif n.skill == "cell-detection" and intent.detection_backend and intent.detection_backend != "stardist":
            n.params["backend"] = intent.detection_backend
        elif n.skill == "cell-segmentation" and intent.segmentation_backend:
            n.params["backend"] = intent.segmentation_backend
        elif n.skill == "cell-classification" and intent.classification_backend:
            n.params["backend"] = intent.classification_backend
        elif n.skill == "geti-hci-dag":
            for k in ("segmentation_backend", "classification_backend"):
                if getattr(intent, k):
                    n.params[k] = getattr(intent, k)
        elif n.skill == "calcium-traces" and intent.detection_backend == "stardist":
            n.params["roi_backend"] = "stardist"
        elif n.skill == "image-inspect" and intent.describe_image:
            n.params["describe"] = True
        elif n.skill == "results-report" and intent.export:
            for k, v in intent.export.items():
                if v:
                    n.params[f"export_{k}"] = list(v)


def compose(intent: IntentSpec, registry: SkillRegistry, fmt: str | None, tile_size: int | None = None) -> PipelinePlan:
    if intent.task == "out_of_scope":
        raise ValueError("cannot plan an out-of-scope request")
    if intent.monolithic and "geti-hci-dag" in registry.skills:
        params: dict[str, Any] = {"measure": True}
        if intent.channel_mapping:
            params["channel_mapping"] = intent.channel_mapping
        for k in ("detection_backend", "segmentation_backend", "classification_backend"):
            if getattr(intent, k):
                params[k] = getattr(intent, k)
        return PipelinePlan(
            name="geti-hci-dag",
            description="Monolithic Geti HCI DAG skill",
            source="template",
            nodes=[PlanNode(id="hci_dag", skill="geti-hci-dag", params=params, inputs={"image": INPUT_REF})],
            outputs=["hci_dag.report"],
        )
    goals = list(GOALS[intent.task])
    if intent.wants_measurements and "morphology-measure" not in goals and intent.task in ("segment", "classify"):
        goals.insert(-1, "morphology-measure")
    if intent.detection_backend == "stardist" and "results-report" in goals:
        # StarDist detects and segments nuclei in one step: it replaces detector + segmenter
        goals = ["stardist-segmentation"] + [g for g in goals if g not in ("cell-detection", "cell-segmentation")]
    nodes = []
    for g in goals:
        spec = registry.get(g)
        nodes.append(PlanNode(id=_NODE_ID.get(g, g), skill=spec.name))
    plan = PipelinePlan(name=intent.task, description=f"Composed for '{intent.task}'", source="rules", nodes=nodes)
    plan = repair(plan, registry, fmt)
    _apply_params(plan, intent, tile_size)
    return plan


def hci_dag_plan(
    registry: SkillRegistry,
    image_format: str,
    channel_mapping: dict[str, Any] | None = None,
    tile_size: int = 640,
    detection_backend: str = "auto",
    measure: bool = True,
    segmentation_backend: str = "auto",
    classification_backend: str = "auto",
) -> PipelinePlan:
    """Fixed ITEP-96794 DAG used inside the geti-hci-dag composite skill."""
    intent = IntentSpec(
        task="full_analysis" if measure else "classify",
        wants_measurements=measure,
        channel_mapping=channel_mapping,
        detection_backend=detection_backend if detection_backend != "auto" else None,
        source="rules",
    )
    plan = compose(intent, registry, image_format, tile_size=tile_size)
    # otsu / markers / morphology are not intent values: set them on the nodes directly
    for n in plan.nodes:
        if n.skill == "cell-segmentation" and segmentation_backend != "auto":
            n.params["backend"] = segmentation_backend
        elif n.skill == "cell-classification" and classification_backend != "auto":
            n.params["backend"] = classification_backend
    plan.name, plan.source = "geti-hci-dag", "template"
    return plan


# --------------------------------------------------------------------------- #
# LLM planner prompt / parsing (used by agents.py)
# --------------------------------------------------------------------------- #
# Compact reply: skill names in order + only user-requested params. Ports are wired by type in
# `validator.repair`, so the LLM never writes ids/inputs (decode time is the dominant planning cost).
PLAN_SCHEMA_HINT = {
    "steps": ["<reader for the image format>", "opencv-preprocess", "<model steps>", "results-report"],
}

PLANNER_INSTRUCTION = """You are the pipeline planner of an Intel microscopy cellular-analysis assistant.
Choose the SMALLEST ordered list of skills that satisfies the user's request for the uploaded image.

Rules:
- Use ONLY skills from the catalog. Never invent skills or params; only set params listed for that skill.
- List steps in execution order: reader -> opencv-preprocess -> model steps -> measurement -> report.
- Pick the reader whose "formats" contains the image format.
- Ports are connected automatically by type: list skill names only, never ids or inputs.
- A rules draft is given: keep it unless the request needs different skills or params.
- End with results-report for analysis, or image-inspect for metadata/channel/description questions.
  Exception: calcium-traces writes its own report; a calcium plan is reader -> calcium-traces only.
- Use geti-hci-dag only when the user asks for the standard / Geti HCI pipeline.
- User-named channels go in opencv-preprocess.params.channel_mapping; set describe=true on image-inspect when asked.
- Set ONLY params the user explicitly asked for; leave all others out (defaults are automatic).
- Do not choose channels yourself unless the user named them; the app asks the user.
- Only if a skill's params are unclear, call load_skill once; otherwise answer directly.
Reply with ONE JSON object only, no prose. Normally the reply is ONLY {"steps": [...]}.
Add "params": {"<skill>": {"<param>": value}} only for a value the user typed in the request; never write a default
(the =value in the catalog), never fill params the user did not mention (every output token costs latency):
{schema}

Skill catalog (in = input ports, ? = optional):
{catalog}
"""


def planner_instruction(registry: SkillRegistry) -> str:
    return PLANNER_INSTRUCTION.replace("{schema}", json.dumps(PLAN_SCHEMA_HINT)).replace(
        "{catalog}", "\n".join(json.dumps(e) for e in registry.planner_catalog())
    )


def planner_request(
    text: str, intent: IntentSpec, fmt: str, image_info: dict[str, Any], errors: list[str], draft: list[str] | None = None
) -> str:
    msg: dict[str, Any] = {
        "user_request": text,
        "intent": intent.model_dump(exclude={"source", "confidence", "reason"}),
        "image": {"format": fmt, **image_info},
    }
    if draft:
        msg["draft_steps"] = draft
    out = json.dumps(msg)
    if errors:
        out += "\n\nYour previous plan was invalid. Fix these errors and reply with corrected JSON:\n- " + "\n- ".join(
            errors[:15]
        )
    return out


def _norm_id(raw: Any) -> str:
    nid = re.sub(r"[^a-z0-9_]", "_", str(raw).strip().lower())
    nid = re.sub(r"_+", "_", nid).strip("_")[:32]
    return nid if nid[:1].isalpha() else f"n_{nid}"[:32]


def parse_plan(data: dict[str, Any]) -> PipelinePlan:
    """Coerce LLM JSON into a PipelinePlan; cosmetic id issues are fixed here, not by another LLM round.

    Accepts the compact form `{"steps": [skill, ...], "params": {skill: {...}}}` or full `nodes`.
    """
    if isinstance(data.get("steps"), list) and "nodes" not in data:
        params = data.get("params") if isinstance(data.get("params"), dict) else {}
        nodes, used = [], set()
        for s in data["steps"]:
            skill = s.get("skill") if isinstance(s, dict) else s
            if not isinstance(skill, str):
                continue
            nid = base = _norm_id(_NODE_ID.get(skill, skill))
            k = 2
            while nid in used:
                nid, k = f"{base[:29]}_{k}", k + 1
            used.add(nid)
            p = (s.get("params") if isinstance(s, dict) else None) or params.get(skill) or {}
            nodes.append({"id": nid, "skill": skill, "params": p if isinstance(p, dict) else {}})
        data = {"name": data.get("name") or "llm-plan", "nodes": nodes,
                "description": data.get("description") or " -> ".join(n["skill"] for n in nodes)}
    data = {k: v for k, v in data.items() if k in ("name", "description", "nodes", "outputs")}
    nodes = data.get("nodes")
    if isinstance(nodes, list):
        ids = {str(n.get("id")): _norm_id(n.get("id") or n.get("skill") or "step") for n in nodes if isinstance(n, dict)}

        def ref(r: Any) -> Any:
            if not isinstance(r, str) or r == INPUT_REF or "." not in r:
                return r
            nid, port = r.split(".", 1)
            return f"{ids.get(nid, nid)}.{port}"

        for n in nodes:
            if isinstance(n, dict):
                n["id"] = ids.get(str(n.get("id")), _norm_id(n.get("skill") or "step"))
                if isinstance(n.get("inputs"), dict):
                    n["inputs"] = {k: ref(v) for k, v in n["inputs"].items()}
        if isinstance(data.get("outputs"), list):
            data["outputs"] = [ref(o) for o in data["outputs"]]
    return PipelinePlan(source="llm", **data)
