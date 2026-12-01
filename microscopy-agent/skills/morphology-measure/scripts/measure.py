# Copyright © 2026 Intel Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Morphology measurement skill (scikit-image regionprops alternative)."""

from __future__ import annotations

import math
from typing import Any

from skimage.measure import regionprops

from microscopy_agent.imaging import rle_decode
from microscopy_agent.ports import Instances, MeasurementTable, TileSet
from microscopy_agent.registry import SkillContext, SkillError


def run(inputs: dict[str, Any], params: dict[str, Any], ctx: SkillContext) -> dict[str, Any]:
    ts: TileSet = inputs["tiles"]
    inst: Instances = inputs["instances"]
    names = ts.stack.channel_names
    raw = ts.stack.data
    req = params.get("channels")
    if req:
        idx = []
        for c in req:
            if isinstance(c, int) and 0 <= c < len(names):
                idx.append(c)
            elif isinstance(c, str) and c in names:
                idx.append(names.index(c))
            else:
                raise SkillError(f"unknown channel {c!r}")
    else:
        idx = list(range(min(64, len(names))))
    px = ts.stack.physical_size_um

    rows = []
    for i, it in enumerate(inst.items):
        mask = rle_decode(it["mask_rle"])
        ox, oy = it["mask_origin"]
        mh, mw = mask.shape
        props = regionprops(mask.astype("uint8"))
        if not props:
            continue
        rp = props[0]
        perim = float(rp.perimeter)
        row: dict[str, Any] = {
            "instance": i,
            "label": it.get("label", ""),
            "centroid_x": round(ox + rp.centroid[1], 2),
            "centroid_y": round(oy + rp.centroid[0], 2),
            "area_px": int(rp.area),
            "perimeter_px": round(perim, 2),
            "eccentricity": round(float(rp.eccentricity), 4),
            "solidity": round(float(rp.solidity), 4),
            "major_axis_px": round(float(rp.axis_major_length), 2),
            "minor_axis_px": round(float(rp.axis_minor_length), 2),
            "circularity": round(4 * math.pi * rp.area / perim**2, 4) if perim > 0 else 0.0,
        }
        if px:
            row["area_um2"] = round(rp.area * px[0] * px[1], 3)
        for c in idx:
            row[f"mean_{names[c]}"] = round(float(raw[c, oy : oy + mh, ox : ox + mw][mask].mean()), 3)
        rows.append(row)
    columns = list(rows[0]) if rows else []
    ctx.log("measured", rows=len(rows), channels=len(idx))
    return {"table": MeasurementTable(rows=rows, columns=columns)}
