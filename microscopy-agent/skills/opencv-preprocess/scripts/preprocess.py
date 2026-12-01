# Copyright © 2026 Intel Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OpenCV preprocess skill: channel mapping + normalisation + grid split."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from microscopy_agent.imaging import grid_tiles, percentile_stretch
from microscopy_agent.ports import ImageStack, TileSet
from microscopy_agent.registry import SkillContext, SkillError


def _resolve(ch: int | str, names: list[str], n: int) -> int:
    if isinstance(ch, int):
        if not 0 <= ch < n:
            raise SkillError(f"channel index {ch} out of range (0..{n - 1})")
        return ch
    lowered = [x.lower() for x in names]
    if ch.lower() in lowered:
        return lowered.index(ch.lower())
    raise SkillError(f"unknown channel name '{ch}'. Available: {names[:32]}")


def _map_channels(stack: ImageStack, cfg: dict[str, Any]) -> tuple[list[np.ndarray], dict[str, Any]]:
    data, names = stack.data, stack.channel_names
    n = data.shape[0]
    strategy = cfg.get("strategy", "auto")
    if strategy == "auto":
        if n == 3:
            idx = [0, 1, 2]
        elif n == 1:
            idx = [0, 0, 0]
        elif n == 2:
            idx = [0, 1, 0]
        else:
            idx = [0, 1, 2]
        planes = [data[i] for i in idx]
        info = {"strategy": "auto", "channels": [names[i] for i in idx], "ambiguous": n > 3}
    elif strategy == "rgb":
        chans = cfg.get("channels") or []
        if len(chans) != 3:
            raise SkillError("strategy 'rgb' needs exactly 3 channels")
        idx = [_resolve(c, names, n) for c in chans]
        planes = [data[i] for i in idx]
        info = {"strategy": "rgb", "channels": [names[i] for i in idx]}
    elif strategy == "groups":
        groups = cfg.get("groups") or []
        if len(groups) != 3:
            raise SkillError("strategy 'groups' needs 3 channel groups")
        planes, labels = [], []
        for g in groups:
            idx = [_resolve(c, names, n) for c in g]
            planes.append(data[idx].max(axis=0))
            labels.append([names[i] for i in idx])
        info = {"strategy": "groups", "groups": labels}
    elif strategy == "grayscale":
        chans = cfg.get("channels") or [0]
        i = _resolve(chans[0], names, n)
        planes = [data[i]] * 3
        info = {"strategy": "grayscale", "channels": [names[i]]}
    elif strategy == "mean":
        m = data.astype(np.float32).mean(axis=0)
        planes = [m] * 3
        info = {"strategy": "mean", "channels": "all"}
    else:
        raise SkillError(f"unknown channel-mapping strategy '{strategy}'")
    return planes, info


def run(inputs: dict[str, Any], params: dict[str, Any], ctx: SkillContext) -> dict[str, Any]:
    stack: ImageStack = inputs["stack"]
    planes, info = _map_channels(stack, params.get("channel_mapping", {}) or {})
    sigma = float(params.get("denoise_sigma", 0))
    lo, hi = float(params.get("lo_pct", 1.0)), float(params.get("hi_pct", 99.0))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) if params.get("clahe") else None

    out = []
    for p in planes:
        p = np.asarray(p, dtype=np.float32)
        if sigma > 0:
            p = cv2.GaussianBlur(p, (0, 0), sigma)
        u8 = percentile_stretch(p, lo, hi)
        if clahe is not None:
            u8 = clahe.apply(u8)
        out.append(u8)
    rgb = np.ascontiguousarray(np.stack(out, axis=-1))
    h, w = rgb.shape[:2]
    tiles = grid_tiles(w, h, int(params.get("tile_size", 640)), int(params.get("overlap", 64)))
    if info.get("ambiguous"):
        ctx.log(
            "multi-channel image mapped with default first-3 channels; "
            "specify channel_mapping for a biologically meaningful view",
            channels=stack.data.shape[0],
        )
    ctx.log("preprocessed", width=w, height=h, tiles=len(tiles), mapping=info)
    return {"tiles": TileSet(rgb=rgb, stack=stack, tiles=tiles, channel_mapping=info)}
