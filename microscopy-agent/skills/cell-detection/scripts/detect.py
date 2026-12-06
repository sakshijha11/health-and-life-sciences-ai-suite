"""Cell-detection skill: geti | rfdetr (OpenVINO IR) | classical backends."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.measure import regionprops
from skimage.segmentation import watershed

from microscopy_agent import gst_engine, models
from microscopy_agent.imaging import nms, otsu_threshold
from microscopy_agent.ports import Detections, TileSet
from microscopy_agent.registry import SkillContext, SkillUnavailable


def foreground(rgb: np.ndarray) -> np.ndarray:
    gray = rgb.max(axis=-1).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (0, 0), 1.0)
    fg = gray > otsu_threshold(gray)
    if fg.mean() > 0.5:  # objects are normally the minority region
        fg = ~fg
    return ndi.binary_opening(fg, iterations=1)


def merge_shallow(labels: np.ndarray, dist: np.ndarray, ratio: float) -> np.ndarray:
    """Merge adjacent watershed regions whose shared border is almost as wide as the thinner region.

    Two touching nuclei meet at a neck narrower than either nucleus (distance-map saddle clearly below
    both peaks); spurious seeds along an elongated cell's ridge meet at a saddle ~ equal to the peak.
    Merge when saddle >= ratio * min(peak_a, peak_b).
    """
    if ratio <= 0 or labels.max() < 2:
        return labels
    n = int(labels.max())
    peak = np.zeros(n + 1)
    peak[1:] = ndi.maximum(dist, labels, index=np.arange(1, n + 1))
    keys, vals = [], []
    for a, b, da, db in (
        (labels[:, :-1], labels[:, 1:], dist[:, :-1], dist[:, 1:]),
        (labels[:-1], labels[1:], dist[:-1], dist[1:]),
    ):
        m = (a != b) & (a > 0) & (b > 0)
        lo, hi = np.minimum(a[m], b[m]).astype(np.int64), np.maximum(a[m], b[m]).astype(np.int64)
        keys.append(lo * (n + 1) + hi)
        vals.append(np.minimum(da[m], db[m]))
    if not keys or not sum(k.size for k in keys):
        return labels
    key, val = np.concatenate(keys), np.concatenate(vals)
    uniq, inv = np.unique(key, return_inverse=True)
    saddle = np.zeros(uniq.size)
    np.maximum.at(saddle, inv, val)
    parent = np.arange(n + 1)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for k, s in zip(uniq, saddle):
        a, b = int(k // (n + 1)), int(k % (n + 1))
        if s >= ratio * min(peak[a], peak[b]):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    roots = np.array([find(i) for i in range(n + 1)])
    _, relabel = np.unique(roots, return_inverse=True)
    return relabel[labels].astype(labels.dtype)


def watershed_labels(rgb: np.ndarray, min_distance: int, merge_ratio: float = 0.95) -> np.ndarray:
    fg = foreground(rgb)
    dist = ndi.distance_transform_edt(fg)
    peaks = peak_local_max(dist, min_distance=min_distance, labels=ndi.label(fg)[0], exclude_border=False)
    markers = np.zeros(dist.shape, dtype=np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    return merge_shallow(watershed(-dist, markers, mask=fg), dist, merge_ratio)


def _classical(ts: TileSet, p: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    labels = watershed_labels(ts.rgb, int(p.get("min_distance_px", 5)), float(p.get("merge_neck_ratio", 0.95)))
    gray = ts.rgb.max(axis=-1)
    bg = float(np.median(gray[labels == 0])) if (labels == 0).any() else 0.0
    lo, hi = int(p.get("min_area_px", 30)), int(p.get("max_area_px", 50000))
    items = []
    for rp in regionprops(labels, intensity_image=gray):
        if not lo <= rp.area <= hi:
            continue
        y0, x0, y1, x1 = rp.bbox
        contrast = (float(rp.intensity_mean) - bg) / 255.0
        items.append(
            {
                "bbox_xyxy_px": [float(x0), float(y0), float(x1), float(y1)],
                "class_id": 0,
                "confidence": round(float(np.clip(0.5 + contrast, 0.0, 1.0)), 4),
            }
        )
    return items, "classical-otsu-watershed (interim)"


def _detr_tile(compiled: Any, tile: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    inp = compiled.inputs[0]
    _, _, H, W = [int(d) for d in inp.get_shape()]
    x = cv2.resize(tile, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    x = ((x - mean) / scale).transpose(2, 0, 1)[np.newaxis]
    res = compiled(x)
    boxes = np.asarray(res[compiled.outputs[0]])[0]  # cx, cy, w, h normalised
    logits = np.asarray(res[compiled.outputs[1]])[0]
    probs = 1.0 / (1.0 + np.exp(-logits))
    return boxes, probs.max(axis=-1), probs.argmax(axis=-1)


def _model_backend(ts: TileSet, p: dict[str, Any], entry: models.ModelEntry) -> tuple[list[dict[str, Any]], str]:
    compiled, info = models.compiled(str(entry.path))
    mean, scale = models.norm_from_info(info)
    thr = float(p.get("threshold", 0.5))
    items = []
    for x0, y0, x1, y1 in ts.tiles:
        tile = ts.rgb[y0:y1, x0:x1]
        tw, th = x1 - x0, y1 - y0
        boxes, scores, cls = _detr_tile(compiled, tile, mean, scale)
        for (cx, cy, bw, bh), s, c in zip(boxes, scores, cls):
            if s < thr:
                continue
            items.append(
                {
                    "bbox_xyxy_px": [
                        round(float(x0 + (cx - bw / 2) * tw), 2),
                        round(float(y0 + (cy - bh / 2) * th), 2),
                        round(float(x0 + (cx + bw / 2) * tw), 2),
                        round(float(y0 + (cy + bh / 2) * th), 2),
                    ],
                    "class_id": int(c),
                    "confidence": round(float(s), 4),
                }
            )
    return nms(items, float(p.get("nms_iou", 0.5))), f"{entry.name} ({entry.kind}, OpenVINO)"


def _gst_backend(ts: TileSet, p: dict[str, Any], entry: models.ModelEntry, ctx: SkillContext | None = None) -> tuple[list[dict[str, Any]], str]:
    """Same model and same output contract as `_model_backend`, executed by a DL Streamer `gvadetect` pipeline."""
    try:
        per_tile, meta = gst_engine.detect(
            [ts.rgb[y0:y1, x0:x1] for x0, y0, x1, y1 in ts.tiles],
            entry.path, "rfdetr", float(p.get("threshold", 0.5)), str(entry.extra.get("device", "CPU")),
        )
    except gst_engine.GstUnavailable as e:
        raise SkillUnavailable(str(e)) from e
    if ctx is not None:
        ctx.log("gstreamer", engine=meta["engine"], model=entry.name, traces=meta["traces"])
    items = []
    for (x0, y0, _, _), dets in zip(ts.tiles, per_tile):
        for d in dets:
            tw, th = d["tile_size"]
            bx0, by0, bx1, by1 = d["bbox_norm"]
            items.append(
                {
                    "bbox_xyxy_px": [round(x0 + bx0 * tw, 2), round(y0 + by0 * th, 2), round(x0 + bx1 * tw, 2), round(y0 + by1 * th, 2)],
                    "class_id": d["class_id"],
                    "confidence": round(d["confidence"], 4),
                }
            )
    return nms(items, float(p.get("nms_iou", 0.5))), f"{entry.name} ({entry.kind}, {meta['engine']})"


def run(inputs: dict[str, Any], params: dict[str, Any], ctx: SkillContext) -> dict[str, Any]:
    ts: TileSet = inputs["tiles"]
    backend = params.get("backend", "auto")
    entry = None
    use_gst = False
    if backend == "gstreamer":  # explicit: run the configured detector through DL Streamer
        entry = models.resolve("detector", "geti_rfdetr") or models.resolve("detector", "rfdetr_coco")
        if entry is None:
            raise SkillUnavailable("no detector model available for the GStreamer engine")
        backend, use_gst = "model", True
    elif backend == "auto":
        entry = models.resolve("detector")
        backend = "model" if entry else "classical"
    elif backend == "geti":
        entry = models.resolve("detector", "geti_rfdetr")
        if entry is None:
            raise SkillUnavailable("no Geti detector configured in models.yaml (model pending)")
        backend = "model"
    elif backend == "rfdetr":
        entry = models.resolve("detector", "rfdetr_coco")
        if entry is None:
            raise SkillUnavailable("RF-DETR IR not found (microscopy_poc/output/rfdetr-base_ov.xml)")
        backend = "model"

    if backend == "model" and entry is not None:
        if use_gst or gst_engine.requested():  # MICRO_ENGINE=gstreamer: same model, DL Streamer executes it
            try:
                items, model_name = _gst_backend(ts, params, entry, ctx)
            except SkillUnavailable as e:
                if use_gst:
                    raise
                ctx.log("GStreamer engine unavailable; using in-process OpenVINO", reason=str(e))
                items, model_name = _model_backend(ts, params, entry)
        else:
            items, model_name = _model_backend(ts, params, entry)
        if not items and params.get("backend", "auto") != "auto":
            # e.g. COCO RF-DETR weights are not trained on cells; let the executor fall back to 'auto'
            raise SkillUnavailable(f"{model_name} found 0 objects (model not trained for this image type)")
    else:
        items, model_name = _classical(ts, params)
    h, w = ts.rgb.shape[:2]
    ctx.log("detected", count=len(items), model=model_name)
    return {"detections": Detections(items=items, model=model_name, image_size=(w, h))}
