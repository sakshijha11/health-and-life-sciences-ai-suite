# Copyright © 2026 Intel Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plan validation + automatic repair.

`validate()` enforces the typed-DAG contract. `repair()` makes
LLM/manual plans executable by substituting fallbacks for unavailable skills,
re-selecting the reader for the input format, and backward-chaining any
missing producers (e.g. inserting reader + preprocess before detection).
"""

from __future__ import annotations

import re
from typing import Any

import jsonschema

from .config import SETTINGS
from .plan import INPUT_REF, PipelinePlan, PlanNode, split_ref
from .ports import CLASSIFIED, DETECTIONS, IMAGE_REF, INSPECTION, INSTANCES, REPORT, is_compatible
from .registry import SkillRegistry, SkillSpec

DELIVERABLE_TYPES = (REPORT, INSPECTION)
_CATEGORY_IDS = {
    "reader": "reader",
    "preprocess": "preprocess",
    "detection": "detect",
    "segmentation": "segment",
    "classification": "classify",
    "measurement": "measure",
    "report": "report",
    "inspection": "inspect",
    "composite": "hci_dag",
}
# When an "objects"-style port accepts several types, prefer the richest one.
_RICHNESS = {CLASSIFIED: 3, INSTANCES: 2, DETECTIONS: 1}


class PlanError(ValueError):
    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


def output_type(plan: PipelinePlan, registry: SkillRegistry, ref: str) -> str | None:
    node_id, port = split_ref(ref)
    try:
        node = plan.node(node_id)
        return registry.get(node.skill).outputs.get(port)
    except KeyError:
        return None


def topo_order(plan: PipelinePlan) -> list[str]:
    deps = {
        n.id: {split_ref(r)[0] for r in n.inputs.values() if r != INPUT_REF} for n in plan.nodes
    }
    order: list[str] = []
    ready = [n.id for n in plan.nodes if not deps[n.id]]
    while ready:
        nid = ready.pop(0)
        order.append(nid)
        for other, d in deps.items():
            if nid in d:
                d.discard(nid)
                if not d and other not in order and other not in ready:
                    ready.append(other)
    if len(order) != len(plan.nodes):
        raise PlanError(["plan has a cycle or references unknown nodes"])
    return order


def validate(plan: PipelinePlan, registry: SkillRegistry, input_format: str | None) -> list[str]:
    errors: list[str] = []
    if not plan.nodes:
        return ["plan has no steps"]
    if len(plan.nodes) > SETTINGS.max_plan_nodes:
        errors.append(f"plan has {len(plan.nodes)} steps (max {SETTINGS.max_plan_nodes})")
    ids = [n.id for n in plan.nodes]
    if len(ids) != len(set(ids)):
        errors.append("duplicate step ids")

    for n in plan.nodes:
        if n.skill not in registry.skills:
            errors.append(f"{n.id}: unknown skill '{n.skill}'")
            continue
        spec = registry.get(n.skill)
        if not spec.available:
            errors.append(f"{n.id}: skill '{n.skill}' is {spec.status}")
        try:
            jsonschema.validate(n.params, spec.params_schema)
        except jsonschema.ValidationError as exc:
            errors.append(f"{n.id}: invalid params: {exc.message}")
        if spec.accepts_formats and input_format and input_format not in spec.accepts_formats:
            errors.append(f"{n.id}: '{n.skill}' cannot read format '{input_format}'")
        for port in n.inputs:
            if port not in spec.inputs:
                errors.append(f"{n.id}: '{n.skill}' has no input port '{port}'")
        for port, pspec in spec.inputs.items():
            ref = n.inputs.get(port)
            if ref is None:
                if pspec.required:
                    errors.append(f"{n.id}: required input '{port}' is not connected")
                continue
            if ref == INPUT_REF:
                if IMAGE_REF not in pspec.types:
                    errors.append(f"{n.id}.{port}: only ImageRef ports may read $input")
                continue
            src_id, _ = split_ref(ref)
            if src_id == n.id:
                errors.append(f"{n.id}.{port}: self reference")
                continue
            produced = output_type(plan, registry, ref)
            if produced is None:
                errors.append(f"{n.id}.{port}: '{ref}' does not exist")
            elif not is_compatible(produced, pspec.types):
                errors.append(f"{n.id}.{port}: got {produced}, expects {pspec.types}")

    if not errors:
        try:
            topo_order(plan)
        except PlanError as exc:
            errors.extend(exc.errors)
    if not plan.outputs:
        errors.append("plan declares no outputs")
    for ref in plan.outputs:
        t = output_type(plan, registry, ref)
        if t is None:
            errors.append(f"output '{ref}' does not exist")
        elif t not in DELIVERABLE_TYPES:
            errors.append(f"output '{ref}' is {t}; outputs must be Report or InspectionReport")
    return errors


# --------------------------------------------------------------------------- #
# Repair / composition helpers
# --------------------------------------------------------------------------- #
def _new_id(plan: PipelinePlan, spec: SkillSpec) -> str:
    base = _CATEGORY_IDS.get(spec.category, re.sub(r"[^a-z0-9]", "_", spec.name))[:28]
    nid, k = base, 2
    existing = {n.id for n in plan.nodes}
    while nid in existing:
        nid, k = f"{base}_{k}", k + 1
    return nid


def _reader_for(registry: SkillRegistry, fmt: str | None) -> SkillSpec | None:
    for s in registry.producers("ImageStack"):
        if s.category == "reader" and (fmt is None or fmt in s.accepts_formats):
            return s
    return None


def _existing_producer(plan: PipelinePlan, registry: SkillRegistry, types: list[str], before: int) -> str | None:
    best, best_rank = None, -1
    for n in plan.nodes[:before]:
        spec = registry.skills.get(n.skill)
        if not spec:
            continue
        for port, t in spec.outputs.items():
            if is_compatible(t, types):
                rank = _RICHNESS.get(t, 0)
                if rank >= best_rank:
                    best, best_rank = f"{n.id}.{port}", rank
    return best


def satisfy(
    plan: PipelinePlan, registry: SkillRegistry, node: PlanNode, fmt: str | None, notes: list[str], depth: int = 0
) -> None:
    """Backward-chain producers for every unconnected required port of `node`."""
    if depth > 10:
        raise PlanError(["could not resolve inputs (dependency chain too deep)"])
    spec = registry.get(node.skill)
    for port, pspec in spec.inputs.items():
        ref = node.inputs.get(port)
        idx = plan.nodes.index(node)
        if ref is not None:
            if ref == INPUT_REF and IMAGE_REF in pspec.types:
                continue
            t = output_type(plan, registry, ref) if ref != INPUT_REF else None
            src = split_ref(ref)[0]
            src_idx = next((i for i, n in enumerate(plan.nodes) if n.id == src), len(plan.nodes))
            if t and is_compatible(t, pspec.types) and src_idx < idx:
                continue
            notes.append(f"rewired {node.id}.{port} (was '{ref}')")
            node.inputs.pop(port)
        if IMAGE_REF in pspec.types:
            node.inputs[port] = INPUT_REF
            continue
        found = _existing_producer(plan, registry, pspec.types, idx)
        if found:
            node.inputs[port] = found
            continue
        if not pspec.required:
            continue
        wanted = pspec.types[0]
        cand = _reader_for(registry, fmt) if wanted == "ImageStack" else None
        if cand is None:
            producers = [p for p in registry.producers(wanted) if p.category != "composite"]
            if not producers:
                raise PlanError([f"no available skill produces {wanted} for {node.id}.{port}"])
            cand = producers[0]
        new = PlanNode(id=_new_id(plan, cand), skill=cand.name)
        plan.nodes.insert(idx, new)
        notes.append(f"inserted '{cand.name}' as {new.id} to provide {node.id}.{port}")
        satisfy(plan, registry, new, fmt, notes, depth + 1)
        out_port = next(p for p, t in cand.outputs.items() if is_compatible(t, pspec.types))
        node.inputs[port] = f"{new.id}.{out_port}"


def repair(plan: PipelinePlan, registry: SkillRegistry, fmt: str | None) -> PipelinePlan:
    plan = plan.model_copy(deep=True)
    notes = plan.notes
    for n in list(plan.nodes):
        if n.skill not in registry.skills:
            continue
        spec = registry.get(n.skill)
        if not spec.available:
            fb = next((f for f in spec.fallbacks if f in registry.skills and registry.get(f).available), None)
            if fb:
                notes.append(f"{n.id}: '{n.skill}' is {spec.status}; using fallback '{fb}'")
                n.skill, n.params = fb, {}
                spec = registry.get(fb)
        if spec.category == "reader" and fmt and fmt not in spec.accepts_formats:
            reader = _reader_for(registry, fmt)
            if reader:
                notes.append(f"{n.id}: '{n.skill}' cannot read {fmt}; using '{reader.name}'")
                n.skill, n.params = reader.name, {}
        # drop params the (possibly substituted) skill does not accept, or whose value is invalid
        props = registry.get(n.skill).params_schema.get("properties", {})
        for k in list(n.params):
            if k not in props:
                notes.append(f"{n.id}: dropped unknown param '{k}'")
                n.params.pop(k)
                continue
            try:
                jsonschema.validate(n.params[k], props[k])
            except jsonschema.ValidationError as exc:
                notes.append(f"{n.id}: dropped invalid {k}={str(n.params[k])[:40]} ({exc.message[:80]}); using default")
                n.params.pop(k)
    for n in list(plan.nodes):
        if n.skill in registry.skills:
            satisfy(plan, registry, n, fmt, notes)
    # order nodes topologically so the list reads like the execution
    try:
        order = topo_order(plan)
        plan.nodes = [plan.node(i) for i in order]
    except PlanError:
        pass
    valid_outputs = [o for o in plan.outputs if output_type(plan, registry, o) in DELIVERABLE_TYPES]
    if not valid_outputs:
        for n in reversed(plan.nodes):
            spec = registry.skills.get(n.skill)
            port = next((p for p, t in (spec.outputs.items() if spec else []) if t in DELIVERABLE_TYPES), None)
            if port:
                valid_outputs = [f"{n.id}.{port}"]
                break
    if not valid_outputs:
        report = registry.get("results-report")
        node = PlanNode(id=_new_id(plan, report), skill=report.name)
        plan.nodes.append(node)
        satisfy(plan, registry, node, fmt, notes)
        valid_outputs = [f"{node.id}.report"]
        notes.append("appended results-report as the deliverable")
    plan.outputs = valid_outputs
    return plan


def validate_or_raise(plan: PipelinePlan, registry: SkillRegistry, fmt: str | None) -> None:
    errs = validate(plan, registry, fmt)
    if errs:
        raise PlanError(errs)


def describe(plan: PipelinePlan) -> dict[str, Any]:
    """Graph form for the UI: nodes + edges."""
    edges = []
    for n in plan.nodes:
        for port, ref in n.inputs.items():
            src = "input" if ref == INPUT_REF else split_ref(ref)[0]
            edges.append({"from": src, "to": n.id, "port": port})
    return {
        "plan_id": plan.plan_id,
        "name": plan.name,
        "source": plan.source,
        "nodes": [{"id": n.id, "skill": n.skill, "params": n.params} for n in plan.nodes],
        "edges": edges,
        "outputs": plan.outputs,
        "notes": plan.notes,
    }
