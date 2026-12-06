"""Cell-segmentation skill: interim per-box Otsu, open micro-sam (box-prompted SAM), Geti SAM / MaskRCNN-SwinT swap-in."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage as ndi

from microscopy_agent import gst_engine, models
from microscopy_agent.imaging import crop_box, otsu_threshold, rle_encode
from microscopy_agent.ports import Detections, Instances, TileSet
from microscopy_agent.registry import SkillContext, SkillUnavailable

SAM_SIDE = 1024  # SAM input: longest side resized to 1024, padded bottom/right
SAM_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
SAM_WINDOW, SAM_OVERLAP = 1024, 128  # large images are encoded window by window at native resolution
SAM_BATCH = 64  # boxes per decoder call


def bright_objects(gray: np.ndarray) -> tuple[bool, float]:
    """Image-level polarity (same rule as detection): objects are the minority side of Otsu."""
    t = otsu_threshold(gray.astype(np.float32))
    return bool((gray > t).mean() <= 0.5), float(t)


def _otsu_mask(gray: np.ndarray, bright: bool = True, fallback_thr: float | None = None) -> np.ndarray:
    """Object mask inside a detection box.

    Polarity comes from the whole image: a tight box around a round cell is mostly foreground, so a
    per-crop "minority side" rule would return the background corners instead of the cell.
    """
    if gray.size == 0:
        return np.zeros_like(gray, dtype=bool)
    g = gray.astype(np.float32)
    t = otsu_threshold(g) if float(g.max() - g.min()) >= 8 else (fallback_thr if fallback_thr is not None else float(g.mean()))
    fg = g > t if bright else g < t
    fg = ndi.binary_fill_holes(fg)
    lab, n = ndi.label(fg)
    if n > 1:
        cy, cx = gray.shape[0] // 2, gray.shape[1] // 2
        keep = int(lab[cy, cx])
        if keep == 0:
            sizes = ndi.sum(fg, lab, index=range(1, n + 1))
            keep = int(np.argmax(sizes)) + 1
        fg = lab == keep
    return fg


def _keep_center(fg: np.ndarray) -> np.ndarray:
    """Fill holes and keep the component under the crop centre (else the largest)."""
    fg = ndi.binary_fill_holes(fg)
    lab, n = ndi.label(fg)
    if n > 1:
        keep = int(lab[fg.shape[0] // 2, fg.shape[1] // 2])
        if keep == 0:
            keep = int(np.argmax(ndi.sum(fg, lab, index=range(1, n + 1)))) + 1
        fg = lab == keep
    return fg


def _windows(w: int, h: int) -> list[tuple[int, int, int, int]]:
    if max(w, h) <= SAM_WINDOW:
        return [(0, 0, w, h)]
    step = SAM_WINDOW - SAM_OVERLAP
    xs = list(range(0, max(1, w - SAM_OVERLAP), step))
    ys = list(range(0, max(1, h - SAM_OVERLAP), step))
    return [(x, y, min(w, x + SAM_WINDOW), min(h, y + SAM_WINDOW)) for y in ys for x in xs]


def _window_for(box: list[float], wins: list[tuple[int, int, int, int]]) -> int:
    """Window containing the box centre where the box sits furthest from the window edge."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    inside = [k for k, (a, b, c, d) in enumerate(wins) if a <= cx < c and b <= cy < d] or list(range(len(wins)))
    return max(inside, key=lambda k: min(x1 - wins[k][0], y1 - wins[k][1], wins[k][2] - x2, wins[k][3] - y2))


def _sam_input(rgb: np.ndarray) -> tuple[np.ndarray, float]:
    """PIL bilinear resize (as SAM's ResizeLongestSide), mean padding (== 0 after the IR's normalisation)."""
    from PIL import Image

    h, w = rgb.shape[:2]
    s = SAM_SIDE / max(h, w)
    nh, nw = int(h * s + 0.5), int(w * s + 0.5)
    x = np.empty((SAM_SIDE, SAM_SIDE, 3), np.float32)
    x[:] = SAM_MEAN
    x[:nh, :nw] = np.asarray(Image.fromarray(np.ascontiguousarray(rgb)).resize((nw, nh), Image.BILINEAR), dtype=np.float32)
    return x.transpose(2, 0, 1)[None], s


def _embeddings_gst(xs: dict[int, np.ndarray], entry: models.ModelEntry, explicit: bool, ctx: SkillContext
                    ) -> tuple[dict[int, np.ndarray], str] | None:
    """SAM image embeddings from DL Streamer (`gvainference`) and the engine label; None -> caller encodes in-process."""
    keys = list(xs)
    imgs = [np.clip(np.rint(xs[k][0].transpose(1, 2, 0)), 0, 255).astype(np.uint8) for k in keys]
    try:
        emb, meta = gst_engine.embed(imgs, entry.path, str(entry.extra.get("device", "CPU")))
    except gst_engine.GstUnavailable as e:
        if explicit:
            raise SkillUnavailable(str(e)) from e
        ctx.log("GStreamer engine unavailable; using in-process OpenVINO", reason=str(e))
        return None
    ctx.log("gstreamer", engine=meta["engine"], model=entry.name, traces=meta["traces"])
    return {k: emb[i:i + 1] for i, k in enumerate(keys)}, meta["engine"]


def _microsam(ts: TileSet, dets: Detections, pad: int, entry: models.ModelEntry, ctx: SkillContext,
              use_gst: bool = False) -> tuple[list[dict[str, Any] | None], str]:
    """micro-sam vit_b_lm IRs (tools/convert_microsam.py): one encoder pass per window, boxes batched.

    With the GStreamer engine the (heavy) encoder runs in a DL Streamer pipeline; the box decoder and the mask
    post-processing are identical for both engines.
    """
    import cv2

    dec_path = Path(str(entry.path).replace("_encoder", "_decoder"))
    if dec_path == entry.path or not dec_path.is_file():
        raise SkillUnavailable(f"micro-sam decoder IR not found next to {entry.path.name} (*_decoder.xml)")
    dec, _ = models.compiled(str(dec_path), "CPU")
    h, w = ts.rgb.shape[:2]
    wins = _windows(w, h)
    by_win: dict[int, list[int]] = {}
    for i, det in enumerate(dets.items):
        by_win.setdefault(_window_for(det["bbox_xyxy_px"], wins), []).append(i)
    out: list[dict[str, Any] | None] = [None] * len(dets.items)
    prepared = {k: _sam_input(ts.rgb[wins[k][1]:wins[k][3], wins[k][0]:wins[k][2]]) for k in by_win}
    got = _embeddings_gst({k: v[0] for k, v in prepared.items()}, entry, use_gst, ctx) if use_gst or gst_engine.requested() else None
    embs, engine = got if got else (None, "OpenVINO")
    if embs is None:
        enc, _ = models.compiled(str(entry.path), "CPU")
    for k, idx in by_win.items():
        wx0, wy0, wx1, wy1 = wins[k]
        x, s = prepared[k]
        emb = embs[k] if embs is not None else enc(x)[0]
        boxes = np.array([dets.items[i]["bbox_xyxy_px"] for i in idx], dtype=np.float32)
        boxes -= np.array([wx0, wy0, wx0, wy0], dtype=np.float32)
        for b0 in range(0, len(idx), SAM_BATCH):
            r = dec([emb, boxes[b0 : b0 + SAM_BATCH] * s])
            low, iou = r["masks"][:, 0], r["iou"][:, 0]
            for j, i in enumerate(idx[b0 : b0 + SAM_BATCH]):
                x1, y1, x2, y2 = dets.items[i]["bbox_xyxy_px"]
                cx0, cy0, cx1, cy1 = crop_box((x1 - pad, y1 - pad, x2 + pad, y2 + pad), w, h)
                # pixel centre in the original image -> 256x256 low-res logit grid (SAM upsamples 4x to 1024)
                gx = (np.arange(cx0, cx1, dtype=np.float32) - wx0 + 0.5) * s / 4 - 0.5
                gy = (np.arange(cy0, cy1, dtype=np.float32) - wy0 + 0.5) * s / 4 - 0.5
                mx, my = np.meshgrid(gx, gy)
                logit = cv2.remap(np.ascontiguousarray(low[j]), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                mask = _keep_center(logit > 0)
                if mask.any():
                    out[i] = {"mask": mask, "origin": [cx0, cy0], "score": round(float(iou[j]), 4)}
    ctx.log("micro-sam", windows=len(by_win), boxes=len(dets.items))
    return out, engine


def run(inputs: dict[str, Any], params: dict[str, Any], ctx: SkillContext) -> dict[str, Any]:
    ts: TileSet = inputs["tiles"]
    dets: Detections = inputs["detections"]
    backend = params.get("backend", "auto")
    use_gst = backend == "gstreamer"  # explicit: micro-sam with the encoder executed by DL Streamer
    if use_gst:
        backend = "microsam"
    if backend in ("geti_sam", "maskrcnn_swint"):
        if models.resolve("segmenter", backend) is None:
            raise SkillUnavailable(f"segmenter '{backend}' not configured in models.yaml (model pending)")
        raise SkillUnavailable(f"segmenter '{backend}' adapter lands with the Geti model export")
    sam = None
    if backend == "microsam":
        sam = models.resolve("segmenter", "microsam_vitb_lm")
        if sam is None:
            raise SkillUnavailable("micro-sam IR not found (run tools/convert_microsam.py; models.yaml segmenter.microsam_vitb_lm)")
    elif backend == "auto":
        auto = models.resolve("segmenter")
        if auto is not None and auto.kind == "sam_box":
            sam = auto
        elif auto is not None:
            ctx.log("configured segmenter found but adapter pending; using interim otsu")

    pad = int(params.get("box_padding_px", 2))
    gray = ts.rgb.max(axis=-1)
    h, w = gray.shape
    sam_out, engine = _microsam(ts, dets, pad, sam, ctx, use_gst) if sam is not None and dets.items else (None, "OpenVINO")
    if sam_out is None:
        bright, gthr = bright_objects(gray)
    items = []
    for k, det in enumerate(dets.items):
        x1, y1, x2, y2 = det["bbox_xyxy_px"]
        extra: dict[str, Any] = {}
        if sam_out is not None:
            if sam_out[k] is None:
                continue
            mask, (cx0, cy0) = sam_out[k]["mask"], sam_out[k]["origin"]
            extra["mask_score"] = sam_out[k]["score"]
        else:
            cx0, cy0, cx1, cy1 = crop_box((x1 - pad, y1 - pad, x2 + pad, y2 + pad), w, h)
            mask = _otsu_mask(gray[cy0:cy1, cx0:cx1], bright, gthr)
        area = int(mask.sum())
        if area == 0:
            continue
        items.append(
            {
                "bbox_xyxy_px": det["bbox_xyxy_px"],
                "class_id": int(det.get("class_id", 0)),
                "confidence": float(det.get("confidence", 1.0)),
                "area_px": area,
                "mask_rle": rle_encode(mask),
                "mask_origin": [cx0, cy0],
                **extra,
            }
        )
    model = f"micro-sam vit_b_lm (box prompts, {engine})" if sam is not None else "classical-otsu (interim)"
    ctx.log("segmented", count=len(items), model=model)
    return {"instances": Instances(items=items, model=model, image_size=(w, h))}
