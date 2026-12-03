"""Pydantic schemas for intents and pipeline plans (planner <-> executor contract)."""

from __future__ import annotations

import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field

Task = Literal["count", "detect", "segment", "classify", "measure", "full_analysis", "inspect", "calcium", "out_of_scope"]

INPUT_REF = "$input"


class IntentSpec(BaseModel):
    """What the user wants, independent of how it is executed (ITEP-96810 step 1)."""

    task: Task = Field(description="Primary analysis task requested")
    wants_measurements: bool = Field(False, description="User asked for morphology/intensity measurements")
    monolithic: bool = Field(False, description="User explicitly asked for the full Geti HCI DAG in one step")
    skip_measurements: bool = Field(False, description="User explicitly asked NOT to measure shapes/morphology")
    channel_mapping: dict[str, Any] | None = Field(
        None, description='Channel mapping, e.g. {"strategy":"rgb","channels":[3,7,12]}'
    )
    detection_backend: Literal["auto", "geti", "rfdetr", "classical", "stardist"] | None = None
    segmentation_backend: Literal["microsam"] | None = Field(None, description="set from the text only (rules)")
    classification_backend: Literal["resnet"] | None = Field(None, description="set from the text only (rules)")
    describe_image: bool = Field(False, description="User wants a natural-language description of the image")
    export: dict[str, list[Any]] | None = Field(
        None, description='Dataset export filter, e.g. {"classes":["T cell"],"channels":["DAPI"],"attributes":["lineage"]}'
    )
    confidence: float = Field(0.5, ge=0, le=1)
    reason: str = ""
    source: Literal["llm", "rules"] = "rules"


class PlanNode(BaseModel):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,31}$")
    skill: str = Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$", max_length=64)
    params: dict[str, Any] = Field(default_factory=dict)
    inputs: dict[str, str] = Field(
        default_factory=dict, description='port -> "$input" or "<node_id>.<output_port>"'
    )


class PipelinePlan(BaseModel):
    plan_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    name: str = "analysis"
    description: str = ""
    source: Literal["llm", "rules", "manual", "memory", "template"] = "rules"
    nodes: list[PlanNode]
    outputs: list[str] = Field(default_factory=list, description='"<node_id>.<port>" deliverables')
    notes: list[str] = Field(default_factory=list, description="Validator/repair notes")

    def node(self, node_id: str) -> PlanNode:
        for n in self.nodes:
            if n.id == node_id:
                return n
        raise KeyError(node_id)


def split_ref(ref: str) -> tuple[str, str]:
    node_id, _, port = ref.partition(".")
    return node_id, port
