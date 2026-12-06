"""Deterministic plan executor (artifact store, retries, fallbacks, timings).

`execute_step` is the unit the ADK workflow wraps as a node (one ADK node per
skill invocation, parallel per DAG level). `run_plan_sync` runs a whole plan
without ADK (CLI, benchmark, the composite geti-hci-dag skill).
Large arrays live only in `RunState.artifacts`; events carry `summary()`s.
"""

from __future__ import annotations

import logging
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import psutil

from .config import SETTINGS
from .plan import INPUT_REF, PipelinePlan, split_ref
from .ports import ImageRef, TileSet, is_compatible
from .registry import SkillContext, SkillError, SkillRegistry, SkillUnavailable
from .validator import topo_order, validate_or_raise

log = logging.getLogger(__name__)


@dataclass
class StepRecord:
    node_id: str
    skill: str
    status: str = "pending"  # ok | fallback | failed | skipped
    executed_skill: str = ""
    attempts: int = 0
    duration_s: float = 0.0
    cpu_percent: float = 0.0
    outputs: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    notes: list[str] = field(default_factory=list)
    engine_trace: list[dict[str, Any]] = field(default_factory=list)  # pipelines generated when a step ran on DL Streamer

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RunState:
    run_id: str
    plan: PipelinePlan
    registry: SkillRegistry
    image_ref: ImageRef
    run_dir: Path
    artifacts: dict[str, Any] = field(default_factory=dict)
    records: dict[str, StepRecord] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    started: float = field(default_factory=time.time)
    duration_s: float = 0.0

    @property
    def status(self) -> str:
        if all(o in self.artifacts for o in self.plan.outputs):
            return "fallback" if any(r.status == "fallback" for r in self.records.values()) else "ok"
        return "failed"

    def deliverables(self) -> dict[str, Any]:
        return {o: self.artifacts[o].summary() for o in self.plan.outputs if o in self.artifacts}

    def summary(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "status": self.status,
            "duration_s": round(self.duration_s, 3),
            "steps": [r.as_dict() for r in self.records.values()],
            "deliverables": self.deliverables(),
        }


class RunStore:
    """Bounded in-process store of recent runs (artifacts are not persisted in ADK sessions)."""

    def __init__(self, max_runs: int = 16):
        self._runs: OrderedDict[str, RunState] = OrderedDict()
        self._lock = threading.Lock()
        self._max = max_runs

    def put(self, state: RunState) -> None:
        with self._lock:
            self._runs[state.run_id] = state
            while len(self._runs) > self._max:
                self._runs.popitem(last=False)

    def get(self, run_id: str) -> RunState:
        with self._lock:
            return self._runs[run_id]

    def drop(self, run_id: str) -> None:
        with self._lock:
            self._runs.pop(run_id, None)


RUNS = RunStore()


def new_run(plan: PipelinePlan, registry: SkillRegistry, image_ref: ImageRef, run_dir: Path | None = None) -> RunState:
    validate_or_raise(plan, registry, image_ref.format)
    run_id = uuid.uuid4().hex[:12]
    run_dir = run_dir or SETTINGS.runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    state = RunState(run_id=run_id, plan=plan, registry=registry, image_ref=image_ref, run_dir=run_dir)
    for n in plan.nodes:
        state.records[n.id] = StepRecord(node_id=n.id, skill=n.skill)
    RUNS.put(state)
    return state


def levels(plan: PipelinePlan) -> list[list[str]]:
    """Group nodes into dependency levels; nodes in one level can run in parallel."""
    depth: dict[str, int] = {}
    for nid in topo_order(plan):
        deps = [split_ref(r)[0] for r in plan.node(nid).inputs.values() if r != INPUT_REF]
        depth[nid] = 1 + max((depth[d] for d in deps), default=-1)
    out: list[list[str]] = [[] for _ in range(max(depth.values(), default=-1) + 1)]
    for nid, d in depth.items():
        out[d].append(nid)
    return out


def _candidates(state: RunState, node_id: str) -> list[tuple[str, dict[str, Any], str]]:
    node = state.plan.node(node_id)
    spec = state.registry.get(node.skill)
    cands = [(node.skill, dict(node.params), "")]
    if node.params.get("backend", "auto") != "auto":
        cands.append((node.skill, {**node.params, "backend": "auto"}, "backend fallback -> auto"))
    for fb in spec.fallbacks:
        if fb in state.registry.skills and state.registry.get(fb).available:
            cands.append((fb, {}, f"skill fallback -> {fb}"))
    return cands


def _map_outputs(orig_outputs: dict[str, str], produced: dict[str, Any]) -> dict[str, Any]:
    """Map a (fallback) skill's outputs onto the original node's port names by type."""
    mapped: dict[str, Any] = {}
    for port, t in orig_outputs.items():
        if port in produced and is_compatible(produced[port].kind, [t]):
            mapped[port] = produced[port]
            continue
        for art in produced.values():
            if is_compatible(art.kind, [t]):
                mapped[port] = art
                break
    return mapped


def execute_step(state: RunState, node_id: str, emit: Callable[[dict[str, Any]], None] | None = None) -> StepRecord:
    node = state.plan.node(node_id)
    rec = state.records[node_id]
    orig_spec = state.registry.get(node.skill)

    inputs: dict[str, Any] = {}
    for port, ref in node.inputs.items():
        if ref == INPUT_REF:
            inputs[port] = state.image_ref
        elif ref in state.artifacts:
            inputs[port] = state.artifacts[ref]
        elif orig_spec.inputs[port].required:
            rec.status, rec.error = "skipped", f"upstream '{ref}' unavailable"
            return rec

    proc = psutil.Process()
    t0, c0 = time.perf_counter(), proc.cpu_times()
    for skill_name, params, note in _candidates(state, node_id):
        spec = state.registry.get(skill_name)
        if any(p.required and p_name not in inputs for p_name, p in spec.inputs.items()):
            continue
        cand_inputs = {k: v for k, v in inputs.items() if k in spec.inputs}
        tries = 2  # one retry for recoverable SkillError
        for attempt in range(tries):
            rec.attempts += 1
            ctx = SkillContext(run_dir=state.run_dir, node_id=node_id, registry=state.registry)
            try:
                produced = spec.load_fn()(cand_inputs, params, ctx)
                outputs = _map_outputs(orig_spec.outputs, produced)
                missing = set(orig_spec.outputs) - set(outputs)
                if missing:
                    raise SkillError(f"{skill_name} did not produce {sorted(missing)}")
                for art in outputs.values():
                    if isinstance(art, TileSet) and len(art.tiles) > SETTINGS.max_tiles:
                        raise SkillUnavailable(
                            f"{len(art.tiles)} tiles exceeds limit {SETTINGS.max_tiles}; use a lower pyramid level"
                        )
                for port, art in outputs.items():
                    state.artifacts[f"{node_id}.{port}"] = art
                rec.outputs = {p: a.summary() for p, a in outputs.items()}
                rec.executed_skill = skill_name
                rec.status = "fallback" if note else "ok"
                if note:
                    rec.notes.append(note)
                rec.engine_trace = [{k: v for k, v in e.items() if k != "node"} for e in ctx.events if e.get("message") == "gstreamer"]
                state.events.extend(ctx.events)
                break
            except SkillUnavailable as exc:
                rec.notes.append(f"{skill_name}: unavailable ({exc})")
                state.events.extend(ctx.events)
                break
            except SkillError as exc:
                rec.error = str(exc)
                rec.notes.append(f"{skill_name}: attempt {attempt + 1} failed ({exc})")
                state.events.extend(ctx.events)
            except Exception as exc:  # noqa: BLE001 - skill bugs must not crash the agent
                rec.error = f"{type(exc).__name__}: {exc}"
                rec.notes.append(f"{skill_name}: error {rec.error}")
                log.debug("skill %s failed\n%s", skill_name, traceback.format_exc())
                state.events.extend(ctx.events)
                break
        if rec.status in ("ok", "fallback"):
            rec.error = ""
            break
    if rec.status == "pending":
        rec.status = "failed"
        rec.error = rec.error or "no available skill could run this step"
    wall = time.perf_counter() - t0
    c1 = proc.cpu_times()
    rec.duration_s = round(wall, 4)
    rec.cpu_percent = round(100 * ((c1.user - c0.user) + (c1.system - c0.system)) / max(wall, 1e-6), 1)
    if emit:
        emit({"type": "step", **rec.as_dict()})
    return rec


def run_plan_sync(
    plan: PipelinePlan,
    registry: SkillRegistry,
    image_ref: ImageRef,
    run_dir: Path | None = None,
    emit: Callable[[dict[str, Any]], None] | None = None,
) -> RunState:
    state = new_run(plan, registry, image_ref, run_dir)
    t0 = time.perf_counter()
    for nid in topo_order(plan):
        execute_step(state, nid, emit)
    state.duration_s = time.perf_counter() - t0
    RUNS.drop(state.run_id)
    return state
