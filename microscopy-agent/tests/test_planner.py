"""Intent rules, composition, validation, repair and LLM-plan coercion (ITEP-96805/96810/96811)."""

from __future__ import annotations

import pytest

from microscopy_agent.plan import INPUT_REF, IntentSpec, PipelinePlan, PlanNode
from microscopy_agent.planner import compose, parse_plan, rule_intent
from microscopy_agent.validator import describe, repair, topo_order, validate
from microscopy_agent.workflow import check_mapping, intent_errors, suggest_mapping


@pytest.mark.parametrize(
    "text,task",
    [
        ("count the cells", "count"),
        ("how many nuclei are there", "count"),
        ("detect cells and draw boxes", "detect"),
        ("segment the nuclei", "segment"),
        ("classify the cell types", "classify"),
        ("measure area and eccentricity", "measure"),
        ("classify and measure the cells", "full_analysis"),
        ("run the standard Geti HCI pipeline", "full_analysis"),
        ("what channels does this image have", "inspect"),
        ("tell me a joke", "out_of_scope"),
    ],
)
def test_rule_intent(text, task):
    assert rule_intent(text).task == task


def test_rule_intent_flags():
    it = rule_intent("classify cells with rf-detr using channels 3, 7 and 12")
    assert it.detection_backend == "rfdetr"
    assert it.channel_mapping == {"strategy": "rgb", "channels": [3, 7, 12]}
    assert rule_intent("run the geti hci dag").monolithic
    assert rule_intent("what channels does this image have").channel_mapping is None


@pytest.mark.parametrize(
    ("text", "seg", "cls"),
    [
        ("segment the cells with SAM", "microsam", None),
        ("use micro-sam to segment nuclei", "microsam", None),
        ("classify the white blood cells in this blood smear", None, "resnet"),
        ("classify cells with resnet-18 and segment anything", "microsam", "resnet"),
        ("segment the same cells again", None, None),
        ("classify the cells", None, None),
    ],
)
def test_rule_intent_open_model_backends(text, seg, cls):
    it = rule_intent(text)
    assert (it.segmentation_backend, it.classification_backend) == (seg, cls)


def test_compose_sets_open_model_backends(registry):
    intent = rule_intent("classify the white blood cells in this blood smear, segment with SAM")
    plan = compose(intent, registry, "png")
    assert validate(plan, registry, "png") == []
    params = {n.skill: n.params for n in plan.nodes}
    assert params["cell-segmentation"]["backend"] == "microsam"
    assert params["cell-classification"]["backend"] == "resnet"

    dag = compose(rule_intent("run the geti hci dag with SAM and resnet"), registry, "png")
    assert [n.skill for n in dag.nodes] == ["geti-hci-dag"]
    assert dag.nodes[0].params["segmentation_backend"] == "microsam"
    assert dag.nodes[0].params["classification_backend"] == "resnet"
    assert validate(dag, registry, "png") == []


def test_hci_dag_plan_passes_backends(registry):
    from microscopy_agent.planner import hci_dag_plan

    plan = hci_dag_plan(registry, "png", segmentation_backend="microsam", classification_backend="resnet")
    params = {n.skill: n.params for n in plan.nodes}
    assert params["cell-segmentation"]["backend"] == "microsam"
    assert params["cell-classification"]["backend"] == "resnet"
    assert validate(plan, registry, "png") == []


@pytest.mark.parametrize("task", ["count", "detect", "segment", "classify", "measure", "full_analysis", "inspect"])
@pytest.mark.parametrize("fmt", ["png", "ome-tiff", "ome-zarr"])
def test_compose_valid_for_every_task_and_format(registry, task, fmt):
    intent = IntentSpec(task=task)
    plan = compose(intent, registry, fmt)
    assert validate(plan, registry, fmt) == []
    assert intent_errors(plan, intent, registry) == []
    topo_order(plan)


def test_compose_monolithic(registry):
    plan = compose(IntentSpec(task="full_analysis", monolithic=True), registry, "ome-zarr")
    assert [n.skill for n in plan.nodes] == ["geti-hci-dag"]


def test_repair_fixes_llm_style_plan(registry, monkeypatch):
    # wrong reader for the format, missing preprocess, unknown param, planned skill, no outputs
    monkeypatch.setattr(registry.get("stardist-segmentation"), "status", "planned")
    bad = PipelinePlan(
        source="llm",
        nodes=[
            PlanNode(id="reader", skill="standard-image-reader", inputs={"image": INPUT_REF}),
            PlanNode(id="seg", skill="stardist-segmentation", params={"foo": 1}),
            PlanNode(id="cls", skill="cell-classification", params={"bogus": True}),
        ],
    )
    fixed = repair(bad, registry, "ome-zarr")
    assert validate(fixed, registry, "ome-zarr") == []
    skills = [n.skill for n in fixed.nodes]
    assert skills[0] == "ome-zarr-reader"
    assert "stardist-segmentation" not in skills and "opencv-preprocess" in skills
    assert skills[-1] == "results-report" and fixed.notes


def test_compose_stardist_replaces_detector_and_segmenter(registry):
    from microscopy_agent.planner import rule_intent

    intent = rule_intent("classify the cells using stardist")
    assert intent.detection_backend == "stardist"
    plan = compose(intent, registry, "ome-tiff")
    skills = [n.skill for n in plan.nodes]
    assert validate(plan, registry, "ome-tiff") == []
    assert "stardist-segmentation" in skills and "cell-detection" not in skills and "cell-segmentation" not in skills
    assert skills[-2:] == ["cell-classification", "results-report"]


def test_validate_catches_type_mismatch(registry):
    plan = PipelinePlan(
        nodes=[
            PlanNode(id="reader", skill="ome-tiff-reader", inputs={"image": INPUT_REF}),
            PlanNode(id="detect", skill="cell-detection", inputs={"tiles": "reader.stack"}),
        ],
        outputs=["detect.detections"],
    )
    errs = validate(plan, registry, "ome-tiff")
    assert any("expects" in e for e in errs) and any("outputs must be" in e for e in errs)


def test_validate_rejects_cycles_and_unknown(registry):
    plan = PipelinePlan(nodes=[PlanNode(id="x", skill="no-such-skill")], outputs=[])
    errs = validate(plan, registry, "png")
    assert any("unknown skill" in e for e in errs)


def test_parse_plan_normalises_ids():
    plan = parse_plan(
        {
            "name": "p",
            "nodes": [
                {"id": "Reader-1", "skill": "standard-image-reader", "inputs": {"image": "$input"}},
                {"id": "cell-detection", "skill": "cell-detection", "inputs": {"tiles": "Reader-1.stack"}},
            ],
            "outputs": ["cell-detection.detections"],
            "extra": "ignored",
        }
    )
    assert [n.id for n in plan.nodes] == ["reader_1", "cell_detection"]
    assert plan.nodes[1].inputs["tiles"] == "reader_1.stack"
    assert plan.outputs == ["cell_detection.detections"] and plan.source == "llm"


def test_intent_errors_flags_missing_capability(registry):
    plan = compose(IntentSpec(task="count"), registry, "png")
    errs = intent_errors(plan, IntentSpec(task="classify"), registry)
    assert errs and "cell-classification" in errs[0]


def test_negation_skips_measurements(registry):
    it = rule_intent("detect the cells and classify them, but skip any shape measurements")
    assert it.task == "classify" and it.skip_measurements and not it.wants_measurements
    assert rule_intent("I don't know how many cells are here, count them").task == "count"
    full = compose(IntentSpec(task="full_analysis"), registry, "png")
    assert any("morphology-measure" in e for e in intent_errors(full, it, registry))


def test_monolithic_intent_requires_dag_skill(registry):
    mono = IntentSpec(task="full_analysis", monolithic=True)
    assert intent_errors(compose(IntentSpec(task="count"), registry, "ome-zarr"), mono, registry)
    assert intent_errors(compose(mono, registry, "ome-zarr"), mono, registry) == []


def test_describe_graph(registry):
    g = describe(compose(IntentSpec(task="segment"), registry, "png"))
    assert g["edges"][0]["from"] == "input" and {n["id"] for n in g["nodes"]} >= {"segment", "report"}


def test_channel_mapping_validation():
    info = {"channels": 5, "channel_names": ["CD3", "CD20", "Ki-67", "DAPI", "CD68"]}
    assert check_mapping({"channel_mapping": {"strategy": "rgb", "channels": ["CD20", 0]}}, info) == {
        "strategy": "rgb",
        "channels": [1, 0, 0],
    }
    assert check_mapping({"channel_mapping": {"strategy": "grayscale", "channels": [3]}}, info)["channels"] == [3]
    for bad in ({"strategy": "rgb", "channels": [9]}, {"strategy": "rgb", "channels": []},
                {"strategy": "x"}, {"strategy": "rgb", "channels": ["__import__"]}, "nope"):
        assert check_mapping({"channel_mapping": bad}, info) is None
    assert suggest_mapping(info)["channels"][-1] == 3  # nuclear marker goes to the last (blue) slot


def test_parse_plan_compact_steps(registry):
    """Compact LLM reply: skill names + params only; ports are wired by repair."""
    data = {"steps": ["standard-image-reader", "opencv-preprocess", "cell-detection", "results-report"],
            "params": {"cell-detection": {"backend": "classical"}}}
    plan = repair(parse_plan(data), registry, "png")
    assert [n.id for n in plan.nodes][-2:] == ["detect", "report"]
    assert plan.node("detect").params == {"backend": "classical"}
    assert validate(plan, registry, "png") == []


def test_parse_plan_compact_duplicate_skills_get_unique_ids():
    plan = parse_plan({"steps": ["cell-detection", {"skill": "cell-detection", "params": {"backend": "rfdetr"}}]})
    assert [n.id for n in plan.nodes] == ["detect", "detect_2"] and plan.nodes[1].params == {"backend": "rfdetr"}
