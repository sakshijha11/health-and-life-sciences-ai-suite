"""Flag-gated DL Streamer engine: default flow untouched, safe fallback, and parity with the in-process OpenVINO path."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest

from microscopy_agent import gst_engine, models
from microscopy_agent.ports import ImageRef, ImageStack, TileSet

ROOT = Path(__file__).resolve().parents[1]
BCCD = ROOT.parent / "microscopy_poc" / "bccd"


class _Ctx:
    node_id = "detect"

    def __init__(self) -> None:
        self.events: list[dict] = []

    def log(self, message: str, **data) -> None:
        self.events.append({"message": message, **data})


def _detect_mod():
    spec = importlib.util.spec_from_file_location("detect", ROOT / "skills" / "cell-detection" / "scripts" / "detect.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tileset(img: str, tiles: list[tuple[int, int, int, int]]) -> TileSet:
    rgb = cv2.cvtColor(cv2.imread(str(BCCD / img)), cv2.COLOR_BGR2RGB)
    stack = ImageStack(data=rgb.mean(-1).astype(np.uint8)[None], channel_names=["x"], source=ImageRef(path=Path(img), format="jpg"))
    return TileSet(stack=stack, rgb=rgb, tiles=tiles, channel_mapping={})


def _iou(a: list[float], b: list[float]) -> float:
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    inter = max(iw, 0) * max(ih, 0)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def test_default_engine_is_inprocess(monkeypatch):
    monkeypatch.delenv("MICRO_ENGINE", raising=False)
    assert not gst_engine.requested()
    monkeypatch.setenv("MICRO_ENGINE", "gstreamer")
    assert gst_engine.requested()


def test_flag_falls_back_to_inprocess_when_dlstreamer_missing(monkeypatch):
    entry = models.resolve("detector", "rfdetr_coco")
    if entry is None or not BCCD.is_dir():
        pytest.skip("RF-DETR IR / BCCD sample not available")
    det = _detect_mod()
    ts = _tileset("BloodImage_00000.jpg", [(0, 0, 640, 480)])
    ref = det.run({"tiles": ts}, {"backend": "rfdetr", "threshold": 0.3}, _Ctx())["detections"]

    monkeypatch.setenv("MICRO_ENGINE", "gstreamer")
    monkeypatch.setenv("MICRO_DLSTREAMER_IMAGE", "does-not-exist/dlstreamer:none")
    monkeypatch.setenv("PATH", "/nonexistent")  # no native gst-launch either
    gst_engine.runtime.cache_clear()
    ctx = _Ctx()
    out = det.run({"tiles": ts}, {"backend": "rfdetr", "threshold": 0.3}, ctx)["detections"]
    gst_engine.runtime.cache_clear()
    assert out.items == ref.items and "OpenVINO" in out.model
    assert any("unavailable" in e["message"] for e in ctx.events)


def test_explicit_gstreamer_backend_raises_unavailable(monkeypatch):
    from microscopy_agent.registry import SkillUnavailable

    if models.resolve("detector", "rfdetr_coco") is None or not BCCD.is_dir():
        pytest.skip("RF-DETR IR / BCCD sample not available")
    monkeypatch.setenv("MICRO_DLSTREAMER_IMAGE", "does-not-exist/dlstreamer:none")
    monkeypatch.setenv("PATH", "/nonexistent")
    gst_engine.runtime.cache_clear()
    with pytest.raises(SkillUnavailable):  # the executor turns this into the 'auto' fallback
        _detect_mod().run({"tiles": _tileset("BloodImage_00000.jpg", [(0, 0, 640, 480)])}, {"backend": "gstreamer"}, _Ctx())
    gst_engine.runtime.cache_clear()


@pytest.fixture(scope="module")
def dlstreamer():
    try:
        return gst_engine.runtime()
    except gst_engine.GstUnavailable as e:
        pytest.skip(str(e))


@pytest.mark.parametrize("img,tiles", [
    ("BloodImage_00000.jpg", [(0, 0, 640, 480)]),
    ("BloodImage_00001.jpg", [(0, 0, 400, 480), (336, 0, 640, 480)]),  # two tile sizes -> two pipeline groups
])
def test_gstreamer_matches_inprocess(dlstreamer, img, tiles):
    entry = models.resolve("detector", "rfdetr_coco")
    if entry is None or not BCCD.is_dir():
        pytest.skip("RF-DETR IR / BCCD sample not available")
    det = _detect_mod()
    ts = _tileset(img, tiles)
    p = {"threshold": 0.3}
    ref, _ = det._model_backend(ts, p, entry)
    got, name = det._gst_backend(ts, p, entry)
    assert "DL Streamer" in name
    assert abs(len(got) - len(ref)) <= max(1, int(0.1 * len(ref)))
    for r in ref:  # every in-process detection above 0.5 confidence has a near-identical DL Streamer twin
        if r["confidence"] < 0.5:
            continue
        best = max(got, key=lambda g: _iou(g["bbox_xyxy_px"], r["bbox_xyxy_px"]), default=None)
        assert best is not None and _iou(best["bbox_xyxy_px"], r["bbox_xyxy_px"]) > 0.9 and best["class_id"] == r["class_id"]


def _classify_mod():
    spec = importlib.util.spec_from_file_location("classify", ROOT / "skills" / "cell-classification" / "scripts" / "classify.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# includes boxes touching the image border so the reflect-padding / ROI rule is exercised
_BOXES = [[100.0, 100.0, 196.0, 196.0], [300.0, 200.0, 420.0, 320.0], [0.0, 300.0, 80.0, 380.0], [560.0, 400.0, 640.0, 480.0]]


def test_classifier_gstreamer_matches_inprocess(dlstreamer):
    entry = models.resolve("classifier", "resnet18_bloodmnist")
    if entry is None or not BCCD.is_dir():
        pytest.skip("ResNet IR / BCCD sample not available")
    cls = _classify_mod()
    rgb = _tileset("BloodImage_00000.jpg", [(0, 0, 640, 480)]).rgb
    labels, ref = cls.resnet_predict(rgb, _BOXES, entry)
    labels_g, got = cls.resnet_predict_gst(_BOXES, rgb, entry)
    assert labels == labels_g and got.shape == ref.shape
    assert (got.argmax(1) == ref.argmax(1)).all()
    assert np.abs(got - ref).max() < 0.3  # DL Streamer resizes without anti-aliasing (INTER_AREA in-process): the 120px crop
    # (2.8x downscale) moves 0.51 -> 0.74; same crops and channel order, so labels agree but probabilities near min_score can flip


def test_classifier_flag_falls_back_when_dlstreamer_missing(monkeypatch):
    entry = models.resolve("classifier", "resnet18_bloodmnist")
    if entry is None or not BCCD.is_dir():
        pytest.skip("ResNet IR / BCCD sample not available")
    from microscopy_agent.registry import SkillUnavailable

    cls = _classify_mod()
    rgb = _tileset("BloodImage_00000.jpg", [(0, 0, 640, 480)]).rgb
    monkeypatch.setenv("MICRO_DLSTREAMER_IMAGE", "does-not-exist/dlstreamer:none")
    monkeypatch.setenv("PATH", "/nonexistent")
    gst_engine.runtime.cache_clear()
    with pytest.raises(SkillUnavailable):
        cls.resnet_predict_gst(_BOXES, rgb, entry)
    gst_engine.runtime.cache_clear()


def test_trace_shows_generated_pipeline(dlstreamer):
    entry = models.resolve("detector", "rfdetr_coco")
    if entry is None or not BCCD.is_dir():
        pytest.skip("RF-DETR IR / BCCD sample not available")
    ctx = _Ctx()
    _detect_mod()._gst_backend(_tileset("BloodImage_00000.jpg", [(0, 0, 640, 480)]), {"threshold": 0.3}, entry, ctx)
    ev = next(e for e in ctx.events if e["message"] == "gstreamer")
    t = ev["traces"][0]
    assert "gvadetect" in t["pipeline"] and "<model>" in t["pipeline"] and t["frames"] == 1 and t["ms"] > 0
    assert "/home" not in t["pipeline"] and "/tmp" not in t["pipeline"]  # scratch and model paths are masked


def test_persistent_container_is_reused(dlstreamer, monkeypatch):
    import subprocess

    monkeypatch.setenv("MICRO_GST_PERSIST", "1")
    entry = models.resolve("detector", "rfdetr_coco")
    if entry is None or not BCCD.is_dir() or dlstreamer.mode != "docker":
        pytest.skip("needs the docker runtime and the RF-DETR IR")
    det, ts = _detect_mod(), _tileset("BloodImage_00000.jpg", [(0, 0, 640, 480)])
    for _ in range(2):
        det._gst_backend(ts, {"threshold": 0.3}, entry)
    names = subprocess.run(["docker", "ps", "-q", "--filter", "name=micro-gst-"], capture_output=True, text=True).stdout.split()
    assert len(names) == 1  # both calls ran in one container (no ~0.5 s `docker run` per call)


def test_step_record_carries_the_pipeline_only_when_flag_is_on(dlstreamer, monkeypatch, tmp_path):
    from microscopy_agent.executor import run_plan_sync
    from microscopy_agent.planner import parse_plan, repair
    from microscopy_agent.registry import SkillRegistry

    if models.resolve("detector", "rfdetr_coco") is None or not BCCD.is_dir():
        pytest.skip("RF-DETR IR / BCCD sample not available")
    reg = SkillRegistry(ROOT / "skills")
    img = ImageRef(path=BCCD / "BloodImage_00000.jpg", format="png")

    def run(backend):
        plan = repair(parse_plan({"steps": [{"skill": "cell-detection", "params": {"backend": backend, "threshold": 0.3}}]}), reg, "png")
        state = run_plan_sync(plan, reg, img, tmp_path / backend)
        return next(r for r in state.records.values() if r.skill == "cell-detection")

    on, off = run("gstreamer"), run("rfdetr")
    assert on.status == "ok" and on.engine_trace and "gvadetect" in on.engine_trace[0]["traces"][0]["pipeline"]
    assert "node" not in on.engine_trace[0]
    assert off.status == "ok" and off.engine_trace == []


def _segment_mod():
    spec = importlib.util.spec_from_file_location("segment", ROOT / "skills" / "cell-segmentation" / "scripts" / "segment.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_segmentation_gstreamer_matches_inprocess(dlstreamer):
    from microscopy_agent.ports import Detections

    if models.resolve("segmenter", "microsam_vitb_lm") is None or not BCCD.is_dir():
        pytest.skip("micro-sam IR / BCCD sample not available")
    seg, ts = _segment_mod(), _tileset("BloodImage_00000.jpg", [(0, 0, 640, 480)])
    dets = Detections(items=[{"bbox_xyxy_px": b, "class_id": 0, "confidence": 1.0} for b in _BOXES], image_size=(640, 480), model="t")
    ref = seg.run({"tiles": ts, "detections": dets}, {"backend": "microsam"}, _Ctx())["instances"]
    ctx = _Ctx()
    got = seg.run({"tiles": ts, "detections": dets}, {"backend": "gstreamer"}, ctx)["instances"]
    assert "DL Streamer" in got.model and "OpenVINO" in ref.model
    assert len(got.items) == len(ref.items) > 0
    for a, b in zip(ref.items, got.items):  # same embedding (to 1e-6) -> same masks (8-bit input rounding aside)
        assert abs(a["area_px"] - b["area_px"]) <= max(3, 0.02 * a["area_px"])
        assert abs(a["mask_score"] - b["mask_score"]) < 0.02
    trace = next(e for e in ctx.events if e["message"] == "gstreamer")["traces"][0]
    assert "gvainference" in trace["pipeline"] and trace["frames"] == 1


def test_segmentation_flag_falls_back_when_dlstreamer_missing(monkeypatch):
    from microscopy_agent.ports import Detections

    if models.resolve("segmenter", "microsam_vitb_lm") is None or not BCCD.is_dir():
        pytest.skip("micro-sam IR / BCCD sample not available")
    seg, ts = _segment_mod(), _tileset("BloodImage_00000.jpg", [(0, 0, 640, 480)])
    dets = Detections(items=[{"bbox_xyxy_px": _BOXES[0], "class_id": 0, "confidence": 1.0}], image_size=(640, 480), model="t")
    ref = seg.run({"tiles": ts, "detections": dets}, {"backend": "microsam"}, _Ctx())["instances"]
    monkeypatch.setenv("MICRO_ENGINE", "gstreamer")
    monkeypatch.setenv("MICRO_DLSTREAMER_IMAGE", "does-not-exist/dlstreamer:none")
    monkeypatch.setenv("PATH", "/nonexistent")
    gst_engine.runtime.cache_clear()
    ctx = _Ctx()
    out = seg.run({"tiles": ts, "detections": dets}, {"backend": "microsam"}, ctx)["instances"]
    gst_engine.runtime.cache_clear()
    assert out.items == ref.items and "OpenVINO" in out.model
    assert any("unavailable" in e["message"] for e in ctx.events)


def test_full_chain_on_gstreamer_matches_inprocess(dlstreamer, tmp_path):
    """detection -> segmentation -> classification through the real executor, once per engine."""
    from microscopy_agent.executor import run_plan_sync
    from microscopy_agent.planner import parse_plan, repair
    from microscopy_agent.registry import SkillRegistry

    if any(models.resolve(s, n) is None for s, n in (("detector", "rfdetr_coco"), ("segmenter", "microsam_vitb_lm"),
                                                      ("classifier", "resnet18_bloodmnist"))) or not BCCD.is_dir():
        pytest.skip("RF-DETR / micro-sam / ResNet IRs or the BCCD sample not available")
    reg = SkillRegistry(ROOT / "skills")
    img = ImageRef(path=BCCD / "BloodImage_00000.jpg", format="png")

    def run(det, seg, cls):
        steps = [{"skill": "cell-detection", "params": {"backend": det, "threshold": 0.3}},
                 {"skill": "cell-segmentation", "params": {"backend": seg}},
                 {"skill": "cell-classification", "params": {"backend": cls}}]
        state = run_plan_sync(repair(parse_plan({"steps": steps}), reg, "png"), reg, img, tmp_path / det)
        assert state.status == "ok", state.summary()
        return state

    ref, gst = run("rfdetr", "microsam", "resnet"), run("gstreamer", "gstreamer", "gstreamer")
    for step in ("detect", "segment", "classify"):
        assert ref.records[step].engine_trace == []
        assert gst.records[step].engine_trace and gst.records[step].executed_skill == ref.records[step].executed_skill
    r, g = ref.artifacts["classify.classified"], gst.artifacts["classify.classified"]
    assert len(r.items) == len(g.items) > 0
    assert sum(a["label"] == b["label"] for a, b in zip(r.items, g.items)) >= 0.8 * len(r.items)
    for a, b in zip(ref.artifacts["segment.instances"].items, gst.artifacts["segment.instances"].items):
        assert abs(a["area_px"] - b["area_px"]) <= max(3, 0.02 * a["area_px"])
