# Copyright © 2026 Intel Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""StarDist 2D nuclei segmentation skill on OpenVINO.

Model: bioimage.io `fearless-crab` "StarDist Fluorescence Nuclei Segmentation" (2D_versatile_fluo,
BSD-3-Clause), TF SavedModel converted to OpenVINO IR by tools/convert_stardist.py. The network outputs
per-pixel object probability (on the even-pixel grid, grid = 2) + 32 radial distances; star-convex polygons
are rebuilt and filtered by greedy non-maximum suppression here (numpy + scikit-image, no TensorFlow /
stardist package at runtime).
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from skimage.draw import polygon as draw_polygon

from microscopy_agent import models
from microscopy_agent.imaging import rle_encode
from microscopy_agent.ports import Instances, TileSet
from microscopy_agent.registry import SkillContext, SkillUnavailable

_NUCLEAR = re.compile(r"\b(dapi|hoechst|nuc\w*|h3)\b", re.I)
TILE, HALO, MIN_IN = 512, 48, 208  # network tiles with overlap so border nuclei are complete


def _gray(ts: TileSet) -> tuple[np.ndarray, str]:
    """Nuclear plane at native bit depth when the image has one, else the mapped 8-bit view."""
    names = ts.stack.channel_names
    nuc = next((i for i, n in enumerate(names) if _NUCLEAR.search(n)), None)
    if nuc is not None and ts.stack.data.shape[1:] == ts.rgb.shape[:2]:
        return ts.stack.data[nuc].astype(np.float32), names[nuc]
    g = ts.rgb.max(axis=-1).astype(np.float32)
    # fluorescence model: objects must be bright; invert bright-field style images (dark nuclei on light)
    if (g > float(np.mean(g))).mean() > 0.5:
        return 255.0 - g, "inverted grey"
    return g, "grey"


def _normalise(g: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(g, (1.0, 99.8))  # bioimage.io scale_range preprocessing
    return ((g - lo) / max(hi - lo, 1e-6)).astype(np.float32)


def predict(net: Any, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """-> prob (H, W), dist (H, W, 32), tiled with overlap."""
    h, w = img.shape
    prob = np.zeros((h, w), np.float32)
    dist = np.zeros((h, w, 32), np.float32)
    step = TILE - 2 * HALO
    for y0 in range(0, h, step):
        for x0 in range(0, w, step):
            ya, xa = max(0, y0 - HALO), max(0, x0 - HALO)
            yb, xb = min(h, y0 + step + HALO), min(w, x0 + step + HALO)
            crop = img[ya:yb, xa:xb]
            th = max(MIN_IN, -(-crop.shape[0] // 16) * 16)
            tw = max(MIN_IN, -(-crop.shape[1] // 16) * 16)
            crop = np.pad(crop, ((0, th - crop.shape[0]), (0, tw - crop.shape[1])))
            out = net([crop[None, :, :, None]])[net.output(0)][0]  # (th, tw, 33)
            ye, xe = min(y0 + step, h), min(x0 + step, w)
            prob[y0:ye, x0:xe] = out[y0 - ya:ye - ya, x0 - xa:xe - xa, 0]
            dist[y0:ye, x0:xe] = out[y0 - ya:ye - ya, x0 - xa:xe - xa, 1:]
    return prob, dist


def polygons_nms(prob: np.ndarray, dist: np.ndarray, prob_thresh: float, nms_thresh: float,
                 stride: int = 2) -> list[tuple[np.ndarray, float, tuple[int, int]]]:
    """Greedy NMS of star-convex polygons (highest probability first, IoU > nms_thresh suppressed)."""
    h, w = prob.shape
    ys, xs = np.nonzero(prob[::stride, ::stride] > prob_thresh)
    ys, xs = ys * stride, xs * stride
    order = np.argsort(-prob[ys, xs], kind="stable")
    phi = np.arange(dist.shape[-1]) * 2 * np.pi / dist.shape[-1]
    occ = np.zeros((h, w), np.int32)
    areas: list[int] = [0]
    kept: list[tuple[tuple[int, int, int, int], float]] = []
    for i in order:
        cy, cx = int(ys[i]), int(xs[i])
        d = dist[cy, cx]
        poly = np.stack([cx + d * np.cos(phi), cy + d * np.sin(phi)], -1)
        x0, y0 = np.floor(poly.min(0)).astype(int)
        x1, y1 = np.ceil(poly.max(0)).astype(int) + 1
        x0, y0, x1, y1 = max(int(x0), 0), max(int(y0), 0), min(int(x1), w), min(int(y1), h)
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        m = np.zeros((y1 - y0, x1 - x0), bool)
        rr, cc = draw_polygon(poly[:, 1] - y0, poly[:, 0] - x0, m.shape)  # pixel centres inside, as in StarDist
        m[rr, cc] = True
        a = int(m.sum())
        if a < 4:
            continue
        labs, inter = np.unique(occ[y0:y1, x0:x1][m], return_counts=True)
        if any(lb and n / (a + areas[lb] - n) > nms_thresh for lb, n in zip(labs, inter)):
            continue
        areas.append(a)
        region = occ[y0:y1, x0:x1]
        region[m & (region == 0)] = len(areas) - 1
        kept.append(((x0, y0, x1, y1), float(prob[cy, cx])))
    # final masks = pixels owned by each kept polygon (higher-probability nuclei win overlaps)
    return [(occ[y0:y1, x0:x1] == lab, p, (x0, y0)) for lab, ((x0, y0, x1, y1), p) in enumerate(kept, start=1)]


def run(inputs: dict[str, Any], params: dict[str, Any], ctx: SkillContext) -> dict[str, Any]:
    entry = models.resolve("segmenter", "stardist_fluo")
    if entry is None:
        raise SkillUnavailable("StarDist IR not found: run tools/convert_stardist.py (models.yaml segmenter.stardist_fluo)")
    ts: TileSet = inputs["tiles"]
    net, _ = models.compiled(str(entry.path), "CPU")
    prob_t = float(params.get("prob_thresh", entry.extra.get("prob_thresh", 0.479)))
    nms_t = float(params.get("nms_thresh", entry.extra.get("nms_thresh", 0.3)))
    g, src = _gray(ts)
    prob, dist = predict(net, _normalise(g))
    items = []
    for mask, p, (x0, y0) in polygons_nms(prob, dist, prob_t, nms_t):
        area = int(mask.sum())
        if area < int(params.get("min_area_px", 10)):
            continue
        yy, xx = np.nonzero(mask)
        items.append({
            "bbox_xyxy_px": [float(x0 + xx.min()), float(y0 + yy.min()), float(x0 + xx.max() + 1), float(y0 + yy.max() + 1)],
            "class_id": 0,
            "confidence": round(p, 4),
            "area_px": area,
            "mask_rle": rle_encode(mask),
            "mask_origin": [x0, y0],
        })
    h, w = g.shape
    ctx.log("stardist segmented", count=len(items), source=src, prob_thresh=prob_t, nms_thresh=nms_t)
    return {"instances": Instances(items=items, model="StarDist 2D_versatile_fluo (OpenVINO)", image_size=(w, h))}
