"""Results-report skill: CSV dataframe + overlay PNG + summary JSON + COCO annotations."""

from __future__ import annotations

import csv
import json
import re
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from microscopy_agent import llm
from microscopy_agent.imaging import rle_decode
from microscopy_agent.ports import Detections, MeasurementTable, Report, TileSet
from microscopy_agent.registry import SkillContext

_PALETTE = [(80, 180, 255), (80, 255, 120), (255, 210, 60), (255, 80, 80), (200, 120, 255), (255, 140, 0)]


def _flatten(item: dict[str, Any], i: int) -> dict[str, Any]:
    x1, y1, x2, y2 = item["bbox_xyxy_px"]
    row: dict[str, Any] = {
        "instance": i,
        "label": item.get("label", ""),
        "class_id": item.get("class_id", 0),
        "score": item.get("score", item.get("confidence")),
        "confidence": item.get("confidence"),
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
    }
    if "area_px" in item:
        row["area_px"] = item["area_px"]
    if "lineage" in item:
        row["lineage"] = item["lineage"]
        row["positive_markers"] = ";".join(item.get("positive_markers", []))
        row["attributes"] = ";".join(item.get("attributes", []))
        row["ambiguous"] = item.get("ambiguous", False)
    for k, v in item.get("features", {}).items():
        if isinstance(v, dict):
            for ck, cv in v.items():
                row[f"{k}_{ck}"] = cv
        elif k not in row:
            row[k] = v
    return row


def _overlay(ts: TileSet, objs: Detections, draw_masks: bool, max_side: int) -> Image.Image:
    base = ts.rgb.copy()
    if draw_masks:
        for it in objs.items:
            if "mask_rle" not in it:
                continue
            m = rle_decode(it["mask_rle"])
            ox, oy = it["mask_origin"]
            color = np.array(_PALETTE[int(it.get("class_id", 0)) % len(_PALETTE)], dtype=np.float32)
            region = base[oy : oy + m.shape[0], ox : ox + m.shape[1]]
            region[m] = (0.55 * region[m] + 0.45 * color).astype(np.uint8)
    img = Image.fromarray(base)
    draw = ImageDraw.Draw(img)
    for it in objs.items:
        color = _PALETTE[int(it.get("class_id", 0)) % len(_PALETTE)]
        draw.rectangle(it["bbox_xyxy_px"], outline=color, width=1)
    scale = max_side / max(img.size)
    if scale < 1:
        img = img.resize((int(img.width * scale), int(img.height * scale)), Image.Resampling.LANCZOS)
    return img


DEFAULT_ATTRIBUTES = ("lineage", "positive_markers", "states", "ambiguous")


def _norm_class(s: str) -> str:
    return re.sub(r"s$", "", re.sub(r"[\s_-]+", " ", str(s).strip().lower()))


def select_items(items: list[dict[str, Any]], classes: list[str] | None) -> list[int]:
    """Indices of items whose label, any lineage level or any state matches one of `classes`."""
    if not classes:
        return list(range(len(items)))
    want = {_norm_class(c) for c in classes}
    keep = []
    for i, it in enumerate(items):
        names = [it.get("label") or "cell", *str(it.get("lineage") or "").split("/"), *it.get("attributes", [])]
        if want & {_norm_class(n) for n in names if n}:
            keep.append(i)
    return keep


def resolve_channels(names: list[str], wanted: list[Any] | None) -> tuple[list[int], list[Any]]:
    """Channel indices for names (case-insensitive) or indices; returns (indices, unmatched)."""
    if not wanted:
        return list(range(len(names))), []
    low = [n.lower() for n in names]
    idx, bad = [], []
    for w in wanted:
        if isinstance(w, int) and not isinstance(w, bool) and 0 <= w < len(names):
            i = w
        elif isinstance(w, str) and w.lower() in low:
            i = low.index(w.lower())
        elif isinstance(w, str) and w.isdigit() and int(w) < len(names):
            i = int(w)
        else:
            bad.append(w)
            continue
        if i not in idx:
            idx.append(i)
    return idx, bad


def _coco(ts: TileSet, objs: Detections, image_name: str, keep: list[int] | None = None,
          attributes: tuple[str, ...] = DEFAULT_ATTRIBUTES, features: dict[int, dict[str, Any]] | None = None,
          export: dict[str, Any] | None = None) -> dict[str, Any]:
    """COCO instance dataset (ITEP-96791/96792): polygons from masks, boxes otherwise; importable into Geti.

    Extended (96792): category `supercategory` = lineage parent (immune/lymphocyte, ...), and per-annotation
    `attributes` with multi-label state markers (e.g. proliferating), positive markers and ambiguity.
    `keep` (cell indices) and `attributes` make the export configurable; ids stay 1..n.
    """
    items = [(i, objs.items[i]) for i in (keep if keep is not None else range(len(objs.items)))]
    labels = sorted({it.get("label") or "cell" for _, it in items}) or ["cell"]
    cat = {name: i + 1 for i, name in enumerate(labels)}
    parent = {}
    for _, it in items:
        lab = it.get("label") or "cell"
        lin = it.get("lineage")
        parent.setdefault(lab, lin.rsplit("/", 1)[0] if lin and "/" in lin else (lin or "cell"))
    h, w = ts.rgb.shape[:2]
    anns = []
    for idx, it in items:
        x1, y1, x2, y2 = (float(v) for v in it["bbox_xyxy_px"])
        seg: list[list[float]] = []
        if "mask_rle" in it:
            m = rle_decode(it["mask_rle"]).astype(np.uint8)
            ox, oy = it["mask_origin"]
            contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            seg = [(c.reshape(-1, 2) + [ox, oy]).astype(float).ravel().tolist() for c in contours if len(c) >= 3]
        ann = {
            "id": len(anns) + 1, "image_id": 1, "category_id": cat[it.get("label") or "cell"],
            "bbox": [x1, y1, x2 - x1, y2 - y1], "area": float(it.get("area_px", (x2 - x1) * (y2 - y1))),
            "segmentation": seg, "iscrowd": 0, "score": it.get("score", it.get("confidence")),
        }
        attrs: dict[str, Any] = {}
        if "lineage" in it:
            full = {
                "lineage": it["lineage"], "positive_markers": it.get("positive_markers", []),
                "states": it.get("attributes", []), "ambiguous": bool(it.get("ambiguous")),
            }
            attrs.update({k: v for k, v in full.items() if k in attributes})
        if "score" in attributes:
            attrs["score"] = ann["score"]
        if "measurements" in attributes and features:
            attrs.update({k: v for k, v in features.get(idx, {}).items()
                          if k not in ("instance", "label", "class_id") and isinstance(v, (int, float, str, bool))})
        if attrs:
            ann["attributes"] = attrs
        anns.append(ann)
    info: dict[str, Any] = {"description": f"Microscopy agent export ({objs.model}); research use only"}
    if export:
        info["export"] = export
    return {
        "info": info,
        "images": [{"id": 1, "file_name": image_name, "width": w, "height": h,
                    "source": ts.stack.source.path.name, "channel_mapping": ts.channel_mapping,
                    "raw_dtype": str(ts.stack.data.dtype), "channel_names": ts.stack.channel_names[:64]}],
        "categories": [{"id": i, "name": n, "supercategory": parent.get(n, "cell")} for n, i in cat.items()],
        "annotations": anns,
    }


_NUCLEAR = re.compile(r"\b(dapi|hoechst|nuc\w*|h3|histone\w*|draq5)\b", re.I)
RAW_EXPORT_MAX_BYTES = 1 << 30


def geti_dataset(out_dir: Path, ts: TileSet, coco: dict[str, Any], stem: str, channels: list[int] | None = None) -> None:
    """Geti / Datumaro COCO import layout (ITEP-96791/96793):
    annotations/instances_default.json + images/default/<stem>.png (the clean 8-bit view the models saw,
    same pixel grid as the annotations), plus raw/<stem>.ome.tif with the selected channels (default all)
    at native bit depth for 16-bit training."""
    import tifffile

    img_name = f"{stem}.png"
    data = dict(coco, images=[dict(coco["images"][0], file_name=img_name)])
    chans = channels if channels else list(range(ts.stack.data.shape[0]))
    raw = ts.stack.data[chans] if len(chans) != ts.stack.data.shape[0] else ts.stack.data
    names = [ts.stack.channel_names[i] for i in chans] if len(ts.stack.channel_names) >= len(chans) else list(ts.stack.channel_names)
    tif = out_dir / "raw.ome.tif"
    raw_ok = raw.shape[1:] == ts.rgb.shape[:2] and raw.nbytes <= RAW_EXPORT_MAX_BYTES
    if raw_ok:
        tifffile.imwrite(tif, raw, ome=True, metadata={"axes": "CYX", "Channel": {"Name": names}})
        data["images"][0]["raw_file"] = f"raw/{stem}.ome.tif"
        data["images"][0]["raw_channels"] = names
    with zipfile.ZipFile(out_dir / "geti_dataset.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("annotations/instances_default.json", json.dumps(data, default=str))
        zf.write(out_dir / "image.png", f"images/default/{img_name}")
        if raw_ok:
            zf.write(tif, f"raw/{stem}.ome.tif")
            tif.unlink()
        zf.writestr("README.txt", (
            "COCO instance dataset exported by the microscopy agent (research use only).\n"
            "Geti: create a detection / instance-segmentation project and import this zip as COCO.\n"
            "images/default/*.png is the 8-bit view used for annotation; raw/*.ome.tif holds the exported channels at "
            f"the native bit depth ({raw.dtype}) on the same pixel grid, for 16-bit training pipelines.\n"
            "Labels are model predictions: review them in Geti before training.\n"))


def spatial_structure(gray: np.ndarray, lag: int = 2) -> float:
    """Autocorrelation at `lag` px: ~0 for pixel noise, > 0.3 for anything with real objects."""
    g = gray[:: max(1, gray.shape[0] // 1024), :: max(1, gray.shape[1] // 1024)].astype(np.float64)
    g -= g.mean()
    v = float((g * g).mean())
    if v <= 0 or min(g.shape) <= lag:
        return 0.0
    return 0.5 * (float((g[:, :-lag] * g[:, lag:]).mean()) + float((g[:-lag] * g[lag:]).mean())) / v


def quality(ts: TileSet, objs: Detections, content_check: bool = True) -> dict[str, Any]:
    """Plain-language checks that tell the user when the numbers should not be trusted."""
    out: list[dict[str, str]] = []

    def add(code: str, level: str, msg: str) -> None:
        out.append({"code": code, "level": level, "message": msg})

    h, w = ts.rgb.shape[:2]
    n = len(objs.items)
    if content_check and llm.served(llm.SETTINGS.vlm_model):
        try:
            kind = llm.image_kind(ts.rgb)
            if not kind["microscopy"]:
                add("not_microscopy", "poor", f"This does not look like a microscopy image ({kind['kind'] or 'other'}: "
                    f"{kind['reason']}). The 'cells' found are edges and textures of the photo, not cells.")
        except llm.LlmError:
            pass
    areas = np.array([it["area_px"] for it in objs.items if "area_px" in it], dtype=np.float64)
    names = ts.stack.channel_names
    mapping = ts.channel_mapping or {}
    picked = mapping.get("channels") if isinstance(mapping.get("channels"), list) else []
    if n == 0:
        add("no_objects", "poor", "No objects were found. Check the channel mapping (include the nuclear channel, "
            "e.g. DAPI) and the image contrast.")
    elif spatial_structure(ts.rgb.max(axis=-1)) < 0.1:
        add("no_structure", "poor", "The image has no spatial structure (it looks like pixel noise), so the "
            "objects found are noise, not cells. Check the file and the channel selection.")
    if areas.size:
        med = float(np.median(areas))
        if med < 40:
            add("objects_too_small", "poor",
                f"Objects are very small (median {med:.0f} px, about {2 * np.sqrt(med / np.pi):.0f} px across). "
                "This looks like a low-magnification overview where single cells are not resolved, so the counts "
                "and classes are not reliable. Use a higher-resolution pyramid level or a cropped tile.")
        cover = float(areas.sum()) / float(h * w)
        if cover > 0.5:
            add("dense", "warn", f"Objects cover {cover:.0%} of the image (dense tissue); touching cells may be "
                "merged or split.")
    if mapping.get("ambiguous"):
        add("default_mapping", "warn", f"This {len(names)}-channel image was shown to the models as its first 3 "
            "channels by default. Pick the channels (include the nuclear one) for a meaningful result.")
    elif len(names) > 3 and picked and not any(_NUCLEAR.search(str(c)) for c in picked) \
            and any(_NUCLEAR.search(c) for c in names):
        add("no_nuclear_channel", "warn", "The selected channels do not include the nuclear stain "
            f"({', '.join(c for c in names if _NUCLEAR.search(c))}); cell outlines may be incomplete.")
    if names == ["R", "G", "B"] or names == ["R", "G", "B", "A"]:
        add("rgb_input", "info", "RGB image: objects are found on the brightest of R, G and B, so for a "
            "fluorescence composite all stains are segmented together.")
    info = getattr(objs, "info", {}) or {}
    if info.get("mode") == "morphology":
        add("shape_classes", "info", "Classes are shape classes (size / elongation), not cell types. Cell types "
            "need named marker channels (e.g. CD3, CD20) or the Geti ResNet classifier.")
    if info.get("uninformative"):
        add("uninformative_markers", "warn", "No clear positive population for: "
            + ", ".join(info["markers"][m] for m in info["uninformative"]) + ".")
    amb = sum(bool(it.get("ambiguous")) for it in objs.items)
    if n and amb / n > 0.1:
        add("ambiguous_phenotypes", "warn", f"{amb} cells ({amb / n:.0%}) are positive for two lineage markers; "
            "check marker bleed-through or touching cells.")
    if "interim" in (objs.model or ""):
        add("interim_models", "info", "Interim models are used (classical segmentation, rule-based classes); "
            "validate against expert annotation before drawing conclusions.")
    levels = {e["level"] for e in out}
    return {"level": "poor" if "poor" in levels else "warn" if "warn" in levels else "ok", "checks": out}


def run(inputs: dict[str, Any], params: dict[str, Any], ctx: SkillContext) -> dict[str, Any]:
    ts: TileSet = inputs["tiles"]
    objs: Detections = inputs["objects"]
    meas: MeasurementTable | None = inputs.get("measurements")
    out_dir = ctx.run_dir / "report"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [_flatten(it, i) for i, it in enumerate(objs.items)]
    by_idx: dict[int, dict[str, Any]] = {}
    if meas is not None:
        by_idx = {r["instance"]: r for r in meas.rows}
        for r in rows:
            for k, v in by_idx.get(r["instance"], {}).items():
                r.setdefault(k, v)
    fields: list[str] = []
    for r in rows:
        fields.extend(k for k in r if k not in fields)
    with open(out_dir / "cells.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields or ["instance"])
        w.writeheader()
        w.writerows(rows)

    _overlay(ts, objs, bool(params.get("draw_masks", True)), int(params.get("overlay_max_side", 2048))).save(
        out_dir / "overlay.png"
    )

    per_class: dict[str, int] = {}
    for it in objs.items:
        key = it.get("label") or ("object" if objs.kind != "ClassifiedInstances" else f"class_{it.get('class_id', 0)}")
        per_class[key] = per_class.get(key, 0) + 1
    areas = [it["area_px"] for it in objs.items if "area_px" in it]
    summary = {
        "object_type": objs.kind,
        "model": objs.model,
        "count": len(objs.items),
        "per_class": per_class,
        "mean_area_px": round(float(np.mean(areas)), 1) if areas else None,
        "median_area_px": round(float(np.median(areas)), 1) if areas else None,
        "image_size": list(objs.image_size),
        "channel_mapping": ts.channel_mapping,
        "raw_dtype": str(ts.stack.data.dtype),
        "measured": meas is not None,
        "quality": quality(ts, objs, bool(params.get("content_check", True))),
        "disclaimer": "Research use only. Not for clinical diagnosis.",
    }
    cls_info = getattr(objs, "info", None)
    if cls_info:
        summary["classification"] = cls_info
        attrs: dict[str, int] = {}
        for it in objs.items:
            for a in it.get("attributes", []):
                attrs[a] = attrs.get(a, 0) + 1
        if attrs:
            summary["per_attribute"] = attrs
        pos: dict[str, int] = {}
        for it in objs.items:
            for mk in it.get("positive_markers", []):
                pos[mk] = pos.get(mk, 0) + 1
        if pos:
            summary["per_marker"] = pos
    Image.fromarray(ts.rgb).save(out_dir / "image.png")  # clean full-resolution image the annotations refer to
    # configurable dataset export (ITEP-96791/96792); the CSV / summary above always keep every cell
    classes = params.get("export_classes") or None
    keep = select_items(objs.items, classes)
    chan_idx, bad_chans = resolve_channels(list(ts.stack.channel_names), params.get("export_channels") or None)
    if not chan_idx:
        chan_idx = list(range(len(ts.stack.channel_names)))
    attributes = tuple(params.get("export_attributes") or DEFAULT_ATTRIBUTES)
    export = None
    if any(params.get(k) for k in ("export_classes", "export_channels", "export_attributes")):
        export = {"classes": classes, "exported": len(keep), "of": len(objs.items),
                  "channels": [ts.stack.channel_names[i] for i in chan_idx], "attributes": list(attributes)}
        if bad_chans:
            export["unmatched_channels"] = bad_chans
        summary["export"] = export
        checks = summary["quality"]["checks"]
        if classes and not keep:
            checks.append({"code": "export_empty", "level": "warn", "message": "No cells matched the export classes "
                           f"({', '.join(classes)}); the COCO / Geti dataset has no annotations."})
        if bad_chans:
            checks.append({"code": "export_channels", "level": "warn", "message": "Export channels not found in "
                           f"the image and skipped: {', '.join(map(str, bad_chans))}."})
        if any(c["level"] == "warn" for c in checks) and summary["quality"]["level"] == "ok":
            summary["quality"]["level"] = "warn"
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    coco = _coco(ts, objs, "image.png", keep, attributes, by_idx, export)
    (out_dir / "annotations.coco.json").write_text(json.dumps(coco, default=str), encoding="utf-8")
    files = {"csv": "cells.csv", "overlay": "overlay.png", "summary": "summary.json", "coco": "annotations.coco.json"}
    if params.get("geti_export", True):
        stem = re.sub(r"[^\w\-]+", "_", ts.stack.source.path.name.split(".")[0])[:48] + "_" + ctx.run_dir.name[:8]
        geti_dataset(out_dir, ts, coco, stem, chan_idx)
        files["geti_dataset"] = "geti_dataset.zip"
    ctx.log("report written", rows=len(rows))
    return {
        "report": Report(
            out_dir=out_dir,
            files=files,
            summary_data=summary,
        )
    }
