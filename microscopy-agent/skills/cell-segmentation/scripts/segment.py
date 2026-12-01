# Copyright © 2026 Intel Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cell-segmentation skill (interim per-box Otsu; Geti SAM / MaskRCNN-SwinT swap-in)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage as ndi

from microscopy_agent import models
from microscopy_agent.imaging import crop_box, otsu_threshold, rle_encode
from microscopy_agent.ports import Detections, Instances, TileSet
from microscopy_agent.registry import SkillContext, SkillUnavailable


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


def run(inputs: dict[str, Any], params: dict[str, Any], ctx: SkillContext) -> dict[str, Any]:
    ts: TileSet = inputs["tiles"]
    dets: Detections = inputs["detections"]
    backend = params.get("backend", "auto")
    if backend in ("geti_sam", "maskrcnn_swint"):
        if models.resolve("segmenter", backend) is None:
            raise SkillUnavailable(f"segmenter '{backend}' not configured in models.yaml (model pending)")
        raise SkillUnavailable(f"segmenter '{backend}' adapter lands with the Geti model export")
    if backend == "auto" and models.resolve("segmenter") is not None:
        ctx.log("configured segmenter found but adapter pending; using interim otsu")

    pad = int(params.get("box_padding_px", 2))
    gray = ts.rgb.max(axis=-1)
    h, w = gray.shape
    bright, gthr = bright_objects(gray)
    items = []
    for det in dets.items:
        x1, y1, x2, y2 = det["bbox_xyxy_px"]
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
            }
        )
    ctx.log("segmented", count=len(items))
    return {"instances": Instances(items=items, model="classical-otsu (interim)", image_size=(w, h))}
