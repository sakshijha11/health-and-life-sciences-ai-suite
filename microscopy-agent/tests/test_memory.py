"""Workflows stored as agent-skill folders (ITEP-96806 manual workflows, ITEP-96809 workflow memory)."""

from __future__ import annotations

import json

import pytest
from google.adk.skills import load_skill_from_dir

from microscopy_agent.memory import WorkflowMemory, signature, slug
from microscopy_agent.plan import IntentSpec, PipelinePlan, PlanNode


def _plan() -> PipelinePlan:
    return PipelinePlan(name="seg", nodes=[PlanNode(id="detect", skill="cell-detection", params={"backend": "classical"}),
                                           PlanNode(id="report", skill="results-report")])


def test_saved_workflow_is_an_adk_loadable_skill_folder(tmp_path):
    mem = WorkflowMemory(root=tmp_path / "wf", legacy_file=tmp_path / "none.json")
    mem.save("Tonsil HCI", _plan(), "Classify tonsil cells")
    d = tmp_path / "wf" / "saved" / "tonsil-hci"
    assert (d / "SKILL.md").is_file() and (d / "references" / "plan.json").is_file()
    skill = load_skill_from_dir(d)
    assert skill.frontmatter.name == "tonsil-hci"
    assert skill.frontmatter.metadata["display_name"] == "Tonsil HCI"
    assert "cell-detection" in skill.instructions
    # lookup is name-insensitive and returns the stored plan
    p = mem.load("tonsil hci")
    assert p and p.source == "manual" and [n.skill for n in p.nodes] == ["cell-detection", "results-report"]
    assert mem.list_saved() == [{"name": "Tonsil HCI", "skill": "tonsil-hci", "description": skill.frontmatter.description,
                                 "steps": ["cell-detection", "results-report"]}]
    assert mem.delete("TONSIL HCI") and mem.load("tonsil hci") is None and not d.exists()


def test_learned_workflow_round_trip_and_counts_uses(tmp_path):
    mem = WorkflowMemory(root=tmp_path / "wf", legacy_file=tmp_path / "none.json")
    intent = IntentSpec(task="segment", wants_measurements=True, detection_backend="stardist")
    assert mem.recall(intent, "png") is None
    mem.remember(intent, "png", _plan(), 1.5)
    mem.remember(intent, "png", _plan(), 2.0)
    got = mem.recall(intent, "png")
    assert got and got.source == "memory"
    d = next((tmp_path / "wf" / "learned").iterdir())
    meta = load_skill_from_dir(d).frontmatter.metadata
    assert meta["signature"] == signature(intent, "png") and meta["uses"] == 2
    assert mem.recall(IntentSpec(task="segment"), "png") is None


def test_legacy_json_is_migrated_once(tmp_path):
    legacy = tmp_path / "workflow_memory.json"
    plan = _plan().model_dump(exclude={"plan_id", "notes"})
    legacy.write_text(json.dumps({"saved": {"tonsil hci": {"plan": plan, "description": "d", "saved_at": 1.0}},
                                  "templates": {"count|png": {"plan": plan, "uses": 3, "last_used": 2.0}}}))
    mem = WorkflowMemory(root=tmp_path / "wf", legacy_file=legacy)
    assert not legacy.exists() and legacy.with_suffix(".json.migrated").exists()
    assert mem.load("tonsil hci") is not None and mem.recall(IntentSpec(task="count"), "png") is not None


@pytest.mark.parametrize("bad", ["../../etc", "a/b", "..", "___"])
def test_names_cannot_escape_the_workflow_folder(tmp_path, bad):
    mem = WorkflowMemory(root=tmp_path / "wf", legacy_file=tmp_path / "none.json")
    try:
        mem.save(bad, _plan())
    except ValueError:
        return
    assert all(p.resolve().is_relative_to((tmp_path / "wf" / "saved").resolve()) for p in (tmp_path / "wf" / "saved").iterdir())
    assert slug(bad) and "/" not in slug(bad) and ".." not in slug(bad)
