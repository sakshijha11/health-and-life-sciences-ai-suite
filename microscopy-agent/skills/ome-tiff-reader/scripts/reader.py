# Copyright © 2026 Intel Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OME-TIFF / TIFF reader skill."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Any

import numpy as np
import tifffile

from microscopy_agent import metadata
from microscopy_agent.ports import ImageStack
from microscopy_agent.registry import SkillContext, SkillError


def _ome_meta(ome_xml: str | None) -> tuple[list[str], tuple[float, float] | None]:
    if not ome_xml:
        return [], None
    try:
        root = ET.fromstring(ome_xml)  # OME-XML from the file, no external entities
    except ET.ParseError:
        return [], None
    ns = {"ome": root.tag.split("}")[0].strip("{")} if root.tag.startswith("{") else {}
    pixels = root.find(".//ome:Pixels", ns) if ns else root.find(".//Pixels")
    if pixels is None:
        return [], None
    chans = pixels.findall("ome:Channel", ns) if ns else pixels.findall("Channel")
    names = [c.get("Name") or c.get("ID") or f"Channel {i}" for i, c in enumerate(chans)]
    phys = None
    if pixels.get("PhysicalSizeY") and pixels.get("PhysicalSizeX"):
        phys = (float(pixels.get("PhysicalSizeY")), float(pixels.get("PhysicalSizeX")))
    return names, phys


def run(inputs: dict[str, Any], params: dict[str, Any], ctx: SkillContext) -> dict[str, Any]:
    ref = inputs["image"]
    series_idx = int(params.get("series", 0))
    max_side = int(params.get("max_side", 4096))
    with tifffile.TiffFile(str(ref.path)) as tf:
        if series_idx >= len(tf.series):
            raise SkillError(f"series {series_idx} out of range (file has {len(tf.series)})")
        series = tf.series[series_idx]
        levels = series.levels if getattr(series, "levels", None) else [series]
        level = params.get("level")
        if level is None:
            level = len(levels) - 1
            for i, lv in enumerate(levels):
                ax = lv.axes
                if max(lv.shape[ax.index("Y")], lv.shape[ax.index("X")]) <= max_side:
                    level = i
                    break
        level = int(level)
        if level >= len(levels):
            raise SkillError(f"level {level} out of range (0..{len(levels) - 1})")
        lv = levels[level]
        data = lv.asarray()
        axes = lv.axes
        names, phys = _ome_meta(tf.ome_metadata)
        instrument = metadata.ome_instrument(tf.ome_metadata)

    # Reduce to (C, Y, X): pick t/z, treat RGB samples ('S') as channels.
    for ax, key in (("T", "t"), ("Z", "z"), ("Q", None), ("I", None)):
        if ax in axes:
            idx = int(params.get(key, 0)) if key else 0
            data = np.take(data, idx, axis=axes.index(ax))
            axes = axes.replace(ax, "")
    if "S" in axes and "C" not in axes:
        axes = axes.replace("S", "C")
    elif "S" in axes:
        data = np.take(data, 0, axis=axes.index("S"))
        axes = axes.replace("S", "")
    if "C" not in axes:
        data = data[np.newaxis]
        axes = "C" + axes
    if set(axes) != {"C", "Y", "X"}:
        raise SkillError(f"unsupported TIFF axes '{lv.axes}'")
    data = np.moveaxis(data, [axes.index("C"), axes.index("Y"), axes.index("X")], [0, 1, 2])

    if len(names) != data.shape[0]:
        names = [f"Channel {i}" for i in range(data.shape[0])]
    if level and phys:
        factor = levels[0].shape[levels[0].axes.index("Y")] / data.shape[1]
        phys = (phys[0] * factor, phys[1] * factor)
    ctx.log("read tiff", level=level, shape=list(data.shape), dtype=str(data.dtype))
    return {
        "stack": ImageStack(
            data=np.ascontiguousarray(data),
            channel_names=names,
            source=ref,
            physical_size_um=phys,
            meta={"format": ref.format, "level": level, "levels": len(levels), "instrument": instrument},
        )
    }
