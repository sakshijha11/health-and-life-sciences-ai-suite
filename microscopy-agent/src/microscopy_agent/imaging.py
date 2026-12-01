# Copyright © 2026 Intel Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared, dependency-light image utilities used by the skills."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def rle_encode(mask: np.ndarray) -> dict[str, Any]:
    """COCO uncompressed RLE (column-major), counts start with a 0-run."""
    h, w = mask.shape
    flat = np.asarray(mask, dtype=bool).flatten(order="F").astype(np.uint8)
    change = np.where(np.diff(flat) != 0)[0] + 1
    bounds = np.concatenate(([0], change, [flat.size]))
    counts = np.diff(bounds).tolist()
    if flat.size and flat[0] == 1:
        counts = [0] + counts
    return {"size": [int(h), int(w)], "counts": [int(c) for c in counts]}


def rle_decode(rle: dict[str, Any]) -> np.ndarray:
    h, w = rle["size"]
    flat = np.zeros(h * w, dtype=np.uint8)
    idx, value = 0, 0
    for count in rle["counts"]:
        if value == 1:
            flat[idx : idx + count] = 1
        idx += count
        value ^= 1
    return flat.reshape((h, w), order="F").astype(bool)


def otsu_threshold(gray: np.ndarray) -> float:
    """Otsu threshold for any integer/float plane (256-bin histogram)."""
    g = np.asarray(gray, dtype=np.float64).ravel()
    if g.size == 0:
        return 0.0
    lo, hi = float(g.min()), float(g.max())
    if hi <= lo:
        return lo
    hist, edges = np.histogram(g, bins=256, range=(lo, hi))
    hist = hist.astype(np.float64)
    centers = (edges[:-1] + edges[1:]) / 2
    omega = np.cumsum(hist)
    mu = np.cumsum(hist * centers)
    total = omega[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = np.where(
            (omega > 0) & (omega < total),
            (mu[-1] * omega / total - mu) ** 2 / (omega * (total - omega) / total),
            0.0,
        )
    return float(centers[int(np.nanargmax(sigma_b))])


def percentile_stretch(plane: np.ndarray, lo_pct: float = 1.0, hi_pct: float = 99.0) -> np.ndarray:
    """Contrast-stretch one plane of any dtype to uint8."""
    p = np.asarray(plane, dtype=np.float32)
    lo, hi = np.percentile(p, (lo_pct, hi_pct))
    if hi <= lo:
        hi = lo + 1.0
    return ((np.clip(p, lo, hi) - lo) / (hi - lo) * 255.0).astype(np.uint8)


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def nms(items: list[dict[str, Any]], iou_thr: float = 0.5) -> list[dict[str, Any]]:
    """Greedy NMS on `bbox_xyxy_px` / `confidence` (merges tile overlaps)."""
    kept: list[dict[str, Any]] = []
    for it in sorted(items, key=lambda d: -d["confidence"]):
        if all(iou(it["bbox_xyxy_px"], k["bbox_xyxy_px"]) < iou_thr for k in kept):
            kept.append(it)
    return kept


def grid_tiles(width: int, height: int, tile: int, overlap: int) -> list[tuple[int, int, int, int]]:
    if tile <= 0 or (width <= tile and height <= tile):
        return [(0, 0, width, height)]
    step = max(1, tile - overlap)
    xs = list(range(0, max(1, width - overlap), step))
    ys = list(range(0, max(1, height - overlap), step))
    tiles = []
    for y0 in ys:
        for x0 in xs:
            x1, y1 = min(width, x0 + tile), min(height, y0 + tile)
            tiles.append((max(0, x1 - tile), max(0, y1 - tile), x1, y1))
    return sorted(set(tiles), key=lambda t: (t[1], t[0]))


def crop_box(box: Sequence[float], width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    return (
        max(0, int(np.floor(x1))),
        max(0, int(np.floor(y1))),
        min(width, int(np.ceil(x2))),
        min(height, int(np.ceil(y2))),
    )
