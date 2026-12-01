# Copyright © 2026 Intel Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Geti HCI DAG composite skill: runs the fixed sub-plan in-process."""

from __future__ import annotations

from typing import Any

from microscopy_agent.registry import SkillContext


def run(inputs: dict[str, Any], params: dict[str, Any], ctx: SkillContext) -> dict[str, Any]:
    from microscopy_agent.executor import run_plan_sync
    from microscopy_agent.planner import hci_dag_plan

    ref = inputs["image"]
    plan = hci_dag_plan(
        ctx.registry,
        image_format=ref.format,
        channel_mapping=params.get("channel_mapping"),
        tile_size=int(params.get("tile_size", 640)),
        detection_backend=params.get("detection_backend", "auto"),
        measure=bool(params.get("measure", True)),
    )
    result = run_plan_sync(plan, ctx.registry, ref, ctx.run_dir / "hci_dag")
    ctx.events.extend(result.events)
    report = result.artifacts[plan.outputs[0]]
    ctx.log("hci dag complete", steps=len(plan.nodes))
    return {"report": report}
