"""Result correctness (not just "it runs"): ground-truth images through the real pipeline."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "skills" / "cell-detection" / "scripts"))

import run_e2e  # noqa: E402
import synth  # noqa: E402


@pytest.fixture(scope="module")
def images(tmp_path_factory):
    return dict(synth.build(tmp_path_factory.mktemp("gt")))


@pytest.mark.parametrize("case_id", ["N01", "N03", "N04", "D01", "S01", "T01", "G02", "M01", "M03", "Z01", "E01", "E02", "N06", "M06",
                                     "W01", "W02", "W04", "C01", "C02", "C04", "C05"])
def test_e2e_case(case_id, images):
    import json

    cases = [json.loads(line) for line in (ROOT / "eval" / "e2e_cases.jsonl").read_text().splitlines() if line.strip()]
    case = next(c for c in cases if c["id"] == case_id)
    rows = asyncio.run(run_e2e.run_cases([case], images))
    assert rows[0]["ok"], rows[0]["why"]


@pytest.mark.parametrize("case_id", ["SD1", "SD3"])
def test_e2e_stardist(case_id, images):
    import json

    from microscopy_agent import models

    if models.resolve("segmenter", "stardist_fluo") is None:
        pytest.skip("StarDist IR not converted (tools/convert_stardist.py)")
    cases = [json.loads(line) for line in (ROOT / "eval" / "e2e_cases.jsonl").read_text().splitlines() if line.strip()]
    rows = asyncio.run(run_e2e.run_cases([next(c for c in cases if c["id"] == case_id)], images))
    assert rows[0]["ok"], rows[0]["why"]


def test_segmentation_mask_is_on_the_cell(images):
    """Regression: a tight box around a round cell is mostly foreground; the mask must not flip to the corners."""
    import importlib.util

    from microscopy_agent.ports import Detections, ImageStack, ImageRef, TileSet

    spec = importlib.util.spec_from_file_location("segment", ROOT / "skills" / "cell-segmentation" / "scripts" / "segment.py")
    seg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(seg)
    yy, xx = np.mgrid[:64, :64]
    g = np.where((yy - 32) ** 2 + (xx - 32) ** 2 <= 100, 220, 20).astype(np.uint8)
    rgb = np.stack([g, g, g], -1)
    stack = ImageStack(data=g[None], channel_names=["x"], source=ImageRef(path=Path("x.png"), format="png"))
    ts = TileSet(stack=stack, rgb=rgb, tiles=[(0, 0, 64, 64)], channel_mapping={})
    dets = Detections(items=[{"bbox_xyxy_px": [22.0, 22.0, 43.0, 43.0], "class_id": 0, "confidence": 1.0}], image_size=(64, 64), model="t")
    item = seg.run({"tiles": ts, "detections": dets}, {}, _Ctx())["instances"].items[0]
    assert abs(item["area_px"] - np.pi * 100) / (np.pi * 100) < 0.15


def _load_skill(folder: str, script: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(script, ROOT / "skills" / folder / "scripts" / f"{script}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_microsam_box_prompt_masks_the_cell():
    """ITEP-96797 open stand-in: micro-sam (OpenVINO) segments the prompted disc, not the box."""
    from microscopy_agent import models
    from microscopy_agent.ports import Detections, ImageRef, ImageStack, TileSet

    if models.resolve("segmenter", "microsam_vitb_lm") is None:
        pytest.skip("micro-sam IR not converted (tools/convert_microsam.py)")
    seg = _load_skill("cell-segmentation", "segment")
    yy, xx = np.mgrid[:256, :256]
    discs = [(80, 80, 22), (170, 160, 30)]
    g = np.full((256, 256), 25, np.uint8)
    for cy, cx, r in discs:
        g[(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = 200
    rgb = np.stack([g, g, g], -1)
    stack = ImageStack(data=g[None], channel_names=["x"], source=ImageRef(path=Path("x.png"), format="png"))
    ts = TileSet(stack=stack, rgb=rgb, tiles=[(0, 0, 256, 256)], channel_mapping={})
    dets = Detections(items=[{"bbox_xyxy_px": [cx - r - 3.0, cy - r - 3.0, cx + r + 3.0, cy + r + 3.0], "class_id": 0, "confidence": 1.0}
                             for cy, cx, r in discs], image_size=(256, 256), model="t")
    inst = seg.run({"tiles": ts, "detections": dets}, {"backend": "microsam"}, _Ctx())["instances"]
    assert inst.model.startswith("micro-sam")
    for item, (_, _, r) in zip(inst.items, discs):
        assert abs(item["area_px"] - np.pi * r * r) / (np.pi * r * r) < 0.15
        assert item["mask_score"] > 0.5


def test_resnet_bloodmnist_classifier_on_test_split():
    """ITEP-96798 open stand-in: the adapter (crop, normalisation from rt_info, softmax) reproduces the
    model's BloodMNIST test accuracy when the box frames the cell like the dataset does."""
    import dataclasses

    from microscopy_agent import models

    entry = models.resolve("classifier", "resnet18_bloodmnist")
    npz = ROOT.parent / "microscopy_poc" / "output" / "resnet_blood" / "data" / "bloodmnist_64.npz"
    if entry is None or not npz.exists():
        pytest.skip("ResNet-18 BloodMNIST IR / data not present (tools/train_resnet_bloodmnist.py)")
    cls = _load_skill("cell-classification", "classify")
    d = np.load(npz)
    x, y = d["test_images"][:160], d["test_labels"].ravel()[:160]
    entry = dataclasses.replace(entry, extra={**entry.extra, "crop_scale": 1.0})
    labels, probs = cls.resnet_predict(np.concatenate(list(x), 1), [[64.0 * i, 0.0, 64.0 * (i + 1), 64.0] for i in range(len(x))], entry)
    assert len(labels) == 8 and labels[0] == "basophil"
    assert (probs.argmax(1) == y).mean() > 0.9


class _Ctx:
    def log(self, *a, **k):
        pass


def test_geti_dataset_export(tmp_path):
    """ITEP-96791/96793: the zip imports as COCO (annotations + clean image on the same pixel grid) and keeps
    the native 16-bit channels."""
    import importlib.util
    import json
    import zipfile

    import tifffile
    from PIL import Image

    from microscopy_agent.imaging import rle_encode
    from microscopy_agent.ports import Detections, ImageRef, ImageStack, TileSet

    spec = importlib.util.spec_from_file_location("report", ROOT / "skills" / "results-report" / "scripts" / "report.py")
    rep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rep)
    yy, xx = np.mgrid[:96, :128]
    disc = (yy - 40) ** 2 + (xx - 60) ** 2 <= 144
    raw = np.stack([np.where(disc, 30000, 500), np.full(disc.shape, 1200)]).astype(np.uint16)
    rgb = np.stack([np.where(disc, 230, 10).astype(np.uint8)] * 3, -1)
    stack = ImageStack(data=raw, channel_names=["DAPI", "CD3"], source=ImageRef(path=Path("tissue.ome.tif"), format="ome-tiff"))
    ts = TileSet(stack=stack, rgb=rgb, tiles=[(0, 0, 128, 96)], channel_mapping={})
    crop = disc[28:53, 48:73]
    dets = Detections(items=[{"bbox_xyxy_px": [48.0, 28.0, 73.0, 53.0], "class_id": 0, "label": "T cell", "score": 0.9,
                              "area_px": int(crop.sum()), "mask_rle": rle_encode(crop), "mask_origin": [48, 28],
                              "lineage": "immune/lymphocyte/T cell", "positive_markers": ["CD3"], "attributes": ["proliferating"]}],
                      image_size=(96, 128), model="t", kind="Instances")
    ctx = _Ctx()
    ctx.run_dir = tmp_path / "abcdef1234"
    out = rep.run({"tiles": ts, "objects": dets}, {"content_check": False}, ctx)["report"]
    assert out.files["geti_dataset"] == "geti_dataset.zip"
    with zipfile.ZipFile(out.out_dir / "geti_dataset.zip") as zf:
        coco = json.loads(zf.read("annotations/instances_default.json"))
        im = coco["images"][0]
        assert f"images/default/{im['file_name']}" in zf.namelist()
        png = np.asarray(Image.open(zf.open(f"images/default/{im['file_name']}")))
        assert png.shape[:2] == (im["height"], im["width"]) == (96, 128)
        assert (png == rgb).all(), "the dataset image must be the clean view, not the overlay"
        poly = np.array(coco["annotations"][0]["segmentation"][0]).reshape(-1, 2)
        assert abs(poly[:, 0].mean() - 60) < 1.5 and abs(poly[:, 1].mean() - 40) < 1.5
        assert coco["categories"][0]["name"] == "T cell"
        assert coco["categories"][0]["supercategory"] == "immune/lymphocyte"  # ITEP-96792 hierarchy
        assert coco["annotations"][0]["attributes"]["states"] == ["proliferating"]  # multi-label states
        t = tifffile.imread(zf.open(im["raw_file"]))
        assert t.dtype == np.uint16 and t.shape == raw.shape and (t == raw).all()
    assert not (out.out_dir / "raw.ome.tif").exists()


def test_configurable_export_filters_classes_channels_attributes(tmp_path):
    """ITEP-96791/96792: export only the requested classes / channels / attributes; the CSV keeps every cell."""
    import csv
    import importlib.util
    import json
    import zipfile

    import tifffile

    from microscopy_agent.ports import Detections, ImageRef, ImageStack, MeasurementTable, TileSet

    spec = importlib.util.spec_from_file_location("report", ROOT / "skills" / "results-report" / "scripts" / "report.py")
    rep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rep)
    raw = np.stack([np.full((64, 64), v, np.uint16) for v in (100, 200, 300)])
    rgb = np.zeros((64, 64, 3), np.uint8)
    stack = ImageStack(data=raw, channel_names=["DAPI", "CD3", "CD68"], source=ImageRef(path=Path("t.ome.tif"), format="ome-tiff"))
    ts = TileSet(stack=stack, rgb=rgb, tiles=[(0, 0, 64, 64)], channel_mapping={})
    cell = lambda x, label, lin: {"bbox_xyxy_px": [x, 10.0, x + 8, 18.0], "class_id": 0, "label": label, "score": 0.8,
                                  "area_px": 64, "lineage": lin, "positive_markers": [], "attributes": []}
    dets = Detections(items=[cell(2.0, "Helper T cell", "immune/lymphocyte/T cell/Helper T cell"),
                             cell(20.0, "Macrophage", "immune/myeloid/Macrophage"),
                             cell(40.0, "Cytotoxic T cell", "immune/lymphocyte/T cell/Cytotoxic T cell")],
                      image_size=(64, 64), model="t", kind="ClassifiedInstances")
    meas = MeasurementTable(rows=[{"instance": i, "area_um2": 10.0 + i} for i in range(3)], columns=["instance", "area_um2"])
    ctx = _Ctx()
    ctx.run_dir = tmp_path / "abcdef1234"
    params = {"content_check": False, "export_classes": ["T cells"], "export_channels": ["cd3", 0, "Ki67"],
              "export_attributes": ["lineage", "measurements"]}
    out = rep.run({"tiles": ts, "objects": dets, "measurements": meas}, params, ctx)["report"]
    coco = json.loads((out.out_dir / "annotations.coco.json").read_text())
    assert [a["id"] for a in coco["annotations"]] == [1, 2]
    assert [c["name"] for c in coco["categories"]] == ["Cytotoxic T cell", "Helper T cell"]
    a = coco["annotations"][1]["attributes"]
    assert a == {"lineage": "immune/lymphocyte/T cell/Cytotoxic T cell", "area_um2": 12.0}
    summary = json.loads((out.out_dir / "summary.json").read_text())
    assert summary["export"]["exported"] == 2 and summary["export"]["of"] == 3
    assert summary["export"]["channels"] == ["CD3", "DAPI"] and summary["export"]["unmatched_channels"] == ["Ki67"]
    assert any(c["code"] == "export_channels" for c in summary["quality"]["checks"])
    assert coco["info"]["export"]["classes"] == ["T cells"]
    with open(out.out_dir / "cells.csv", newline="") as f:
        assert len(list(csv.DictReader(f))) == 3
    with zipfile.ZipFile(out.out_dir / "geti_dataset.zip") as zf:
        z = json.loads(zf.read("annotations/instances_default.json"))
        assert len(z["annotations"]) == 2 and z["images"][0]["raw_channels"] == ["CD3", "DAPI"]
        t = tifffile.imread(zf.open(z["images"][0]["raw_file"]))
        assert t.shape == (2, 64, 64) and (t[0] == 200).all() and (t[1] == 100).all()


def test_export_spec_parsing():
    from microscopy_agent.planner import compose, export_spec, rule_intent
    from microscopy_agent.registry import SkillRegistry

    text = "classify the cells and export only T cells and macrophages with channels DAPI and CD3 including lineage and measurements"
    spec, rest = export_spec(text)
    assert spec == {"classes": ["t cell", "macrophage"], "channels": ["DAPI", "CD3"], "attributes": ["lineage", "measurements"]}
    assert "export" not in rest
    assert export_spec("count the nuclei")[0] is None
    intent = rule_intent(text)
    assert intent.export == spec
    assert not intent.channel_mapping  # export channels are not the models' channel mapping
    reg = SkillRegistry(ROOT / "skills")
    plan = compose(intent, reg, "ome-tiff")
    rep = next(n for n in plan.nodes if n.skill == "results-report")
    assert rep.params["export_classes"] == ["t cell", "macrophage"]
    assert rep.params["export_attributes"] == ["lineage", "measurements"]


def test_dicom_reader_assembles_tiles_without_phi(images, tmp_path):
    import importlib.util
    import json

    from microscopy_agent import guardrails, probe
    from microscopy_agent.ports import ImageRef

    path = images["multiplex_wsi.dcm"][0]
    assert guardrails.sniff_format(path) == "dicom"
    assert probe.probe(path, "dicom")["channels"] == 6
    spec = importlib.util.spec_from_file_location("dcm", ROOT / "skills" / "dicom-reader" / "scripts" / "reader.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    st = mod.run({"image": ImageRef(path=path, format="dicom")}, {}, _Ctx())["stack"]
    truth, _ = synth.multiplex()
    assert np.array_equal(st.data, truth)  # 6 optical paths x 2x2 tiles back in place
    assert st.channel_names == synth.MULTIPLEX_CHANNELS
    assert st.physical_size_um == pytest.approx((0.5, 0.5))
    inst = st.meta["instrument"]
    assert inst["modality"] == "SM" and inst["optical_paths"][0]["illumination_nm"] == 405
    assert inst["phi_tags_present"] == ["PatientName", "PatientID"]
    assert "Synthetic" not in json.dumps(inst, default=str) and "SYN-0001" not in json.dumps(inst, default=str)


def test_dicom_upload_checks(images, tmp_path):
    from microscopy_agent import guardrails, probe

    with pytest.raises(guardrails.UploadRejected, match="radiology"):
        probe.probe(images["ct_slice.dcm"][0], "dicom")
    fake = tmp_path / "fake.dcm"
    fake.write_bytes(images["nuclei.png"][0].read_bytes())
    with pytest.raises(guardrails.UploadRejected, match="does not match"):
        guardrails.sniff_format(fake)


def test_ome_instrument_metadata():
    from microscopy_agent.metadata import instrument_summary, ome_instrument

    xml = (
        '<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06"><Instrument ID="Instrument:0">'
        '<Microscope Manufacturer="Zeiss" Model="Axio Observer" Type="Inverted"/>'
        '<Laser ID="LightSource:0" Wavelength="488"/><Detector ID="Detector:0" Model="ORCA" Type="CMOS"/>'
        '<Objective ID="Objective:0" NominalMagnification="40" LensNA="1.3" Immersion="Oil"/></Instrument>'
        '<Image ID="Image:0"><AcquisitionDate>2026-01-02T03:04:05</AcquisitionDate><Pixels ID="Pixels:0" DimensionOrder="XYCZT" '
        'Type="uint16" SizeX="1" SizeY="1" SizeC="1" SizeZ="1" SizeT="1"><Channel ID="Channel:0" Name="GFP<script>" '
        'ExcitationWavelength="488" EmissionWavelength="510"/></Pixels></Image></OME>'
    ).replace("<script>", "&lt;script&gt;")
    inst = ome_instrument(xml)
    assert inst["objective"] == {"magnification": "40", "na": "1.3", "immersion": "Oil"}
    assert inst["channels"][0]["name"] == "GFPscript"  # markup stripped before it can reach a prompt
    text = " ".join(instrument_summary(inst))
    assert "Zeiss Axio Observer" in text and "40x NA 1.3 Oil" in text and "ex 488/em 510" in text


def test_watershed_keeps_elongated_and_splits_touching():
    import detect

    yy, xx = np.mgrid[:120, :200]
    img = np.zeros((120, 200), np.uint8)
    img[((xx - 50) / 22.0) ** 2 + ((yy - 60) / 6.0) ** 2 <= 1] = 220  # one elongated cell
    for cx in (130, 145):  # two touching nuclei (centre distance 1.5 r)
        img[(xx - cx) ** 2 + (yy - 60) ** 2 <= 100] = 220
    labels = detect.watershed_labels(np.stack([img] * 3, -1), 5)
    left, right = np.unique(labels[:, :90]), np.unique(labels[:, 100:])
    assert len(left[left > 0]) == 1
    assert len(right[right > 0]) == 2


def test_quality_flags_noise():
    import importlib.util

    spec = importlib.util.spec_from_file_location("report", ROOT / "skills" / "results-report" / "scripts" / "report.py")
    rep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rep)
    rng = np.random.default_rng(0)
    assert rep.spatial_structure(rng.integers(0, 255, (256, 256)).astype(np.uint8)) < 0.1
    yy, xx = np.mgrid[:256, :256]
    assert rep.spatial_structure(((yy // 16 + xx // 16) % 2 * 200).astype(np.uint8)) > 0.5


def test_terse_commands_need_an_image():
    from microscopy_agent import guardrails

    assert guardrails.check_input("full analysis", has_image=True).allowed
    assert not guardrails.check_input("full analysis", has_image=False).allowed
    assert not guardrails.check_input("analyse the stock market", has_image=True).allowed


@pytest.mark.parametrize(
    "text,task",
    [
        ("what is the size and bit depth of this image?", "inspect"),
        ("what is the pixel size?", "inspect"),
        ("how many CD3+ cells are there?", "classify"),
        ("how many elongated cells are there?", "classify"),
        ("how many T cells?", "classify"),
        ("measure the cell size", "measure"),
        ("which microscope, objective and wavelengths were used?", "inspect"),
        ("show the DICOM header", "inspect"),
        ("analyse the calcium traces", "calcium"),
        ("how many cells are firing?", "calcium"),
        ("plot dF/F for each GCaMP cell", "calcium"),
        ("count the cells", "count"),
    ],
)
def test_rule_intent(text, task):
    from microscopy_agent.planner import rule_intent

    assert rule_intent(text).task == task


def test_calcium_traces_on_video_writes_annotated_video(tmp_path):
    """ITEP-96795/96808: MP4 in -> ROIs, events, frame rate from the container, annotated MP4 + WebP preview out."""
    import importlib.util
    import json

    from PIL import Image

    from microscopy_agent.ports import ImageRef

    spec = importlib.util.spec_from_file_location("traces", ROOT / "skills" / "calcium-traces" / "scripts" / "traces.py")
    tr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tr)
    mp4 = tmp_path / "calcium.mp4"
    gt = synth.calcium_video(mp4)
    ctx = _Ctx()
    ctx.run_dir = tmp_path / "run"
    out = tr.run({"image": ImageRef(path=mp4, format="video")}, {}, ctx)["report"]
    s = json.loads((out.out_dir / "summary.json").read_text())
    assert s["source_format"] == "video" and s["calcium"]["frames"] == 200
    assert s["calcium"]["frame_interval_s"] == pytest.approx(0.1)
    assert abs(s["count"] - len(gt["cells"])) <= 3 and s["calcium"]["events_total"] > 0
    assert out.files["video"] == "overlay.mp4" and (out.out_dir / "overlay.mp4").stat().st_size > 0
    with Image.open(out.out_dir / "overlay.webp") as im:
        assert im.n_frames > 1


def test_video_upload_routes_to_calcium():
    from microscopy_agent.planner import compose, rule_intent
    from microscopy_agent.registry import SkillRegistry

    reg = SkillRegistry(ROOT / "skills")
    assert "video" in reg.get("calcium-traces").accepts_formats
    intent = rule_intent("find the firing cells using stardist")
    intent.task = "calcium"
    plan = compose(intent, reg, "video")
    assert [n.skill for n in plan.nodes] == ["calcium-traces"]
    assert plan.nodes[0].params.get("roi_backend") == "stardist"


def test_llm_narrative_keeps_exact_numbers():
    from microscopy_agent import agents

    s = {"deliverables": {"r": {"type": "Report", "count": 90, "model": "m", "per_class": {"B cell": 18},
                                "classification": {"mode": "markers", "definitions": {}}, "per_marker": {"CD20": 18}}}}
    assert "CD20+ 18" in " ".join(agents.measured_lines(s))


@pytest.mark.parametrize(
    "out,safe,cat",
    [
        ("Safety: Safe\nCategories: None", True, ""),
        ("Safety: Controversial\nCategories: Politically Sensitive Topics", True, ""),
        ("Safety: Unsafe\nCategories: Violent", False, "Violent"),
        ("unsafe\nS1", False, "S1"),
        ("safe", True, ""),
    ],
)
def test_guard_parsing(monkeypatch, out, safe, cat):
    from microscopy_agent import llm

    monkeypatch.setattr(llm, "_chat", lambda *a, **k: out)
    assert llm.guard_check("x") == (safe, cat)


def test_harvest_prompts_redacts_dedups_and_skips_known(tmp_path):
    """Independent eval set: real requests from the session store, PHI-redacted, minus the developer-written cases."""
    import json
    import sqlite3

    import harvest_prompts

    db = tmp_path / "sessions.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE events (session_id TEXT, timestamp REAL, event_data TEXT)")
    img = {"author": "user", "actions": {"state_delta": {"image": {"format": "ome-tiff", "name": "secret_study.tif",
                                                                    "info": {"channels": 5}}}}}
    msg = lambda t: {"author": "user", "content": {"role": "user", "parts": [{"text": t}]}}  # noqa: E731
    events = [img, msg("count the cells"), msg("Count T cells for patient John Smith, MRN: AB12345"),
              msg("count t cells for patient John Smith, MRN: AB12345?"), msg('{"channel_mapping": {}}'),
              {"author": "agent", "content": {"role": "model", "parts": [{"text": "Found 12 cells"}]}}]
    con.executemany("INSERT INTO events VALUES (?, ?, ?)", [("s1", float(i), json.dumps(e)) for i, e in enumerate(events)])
    con.commit()
    con.close()
    rows = harvest_prompts.harvest(db)
    assert len(rows) == 1  # "count the cells" is a developer case; the repeat and the HITL answer are dropped
    r = rows[0]
    assert "John" not in r["text"] and "AB12345" not in r["text"] and set(r["_meta"]["phi_redacted"]) >= {"mrn"}
    assert r["image"] == "ometiff" and r["task"] == [] and r["expect"] == ""
    assert "secret_study" not in json.dumps(r)
