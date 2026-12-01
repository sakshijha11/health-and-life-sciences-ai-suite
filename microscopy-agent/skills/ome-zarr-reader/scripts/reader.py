# Copyright © 2026 Intel Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OME-Zarr reader skill."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import zarr

from microscopy_agent.ports import ImageStack
from microscopy_agent.registry import SkillContext, SkillError


def _find_image_group(root: Path, series: int) -> tuple[Any, dict[str, Any]]:
    grp = zarr.open_group(str(root), mode="r")
    attrs = dict(grp.attrs)
    if "multiscales" in attrs:
        return grp, attrs
    # bioformats2raw layout: series live in numbered sub-groups.
    key = str(series)
    if key in grp:
        sub = grp[key]
        sub_attrs = dict(sub.attrs)
        if "multiscales" in sub_attrs:
            return sub, sub_attrs
    raise SkillError(f"No OME-NGFF multiscales found in {root.name} (series {series})")


def run(inputs: dict[str, Any], params: dict[str, Any], ctx: SkillContext) -> dict[str, Any]:
    ref = inputs["image"]
    grp, attrs = _find_image_group(Path(ref.path), int(params.get("series", 0)))
    ms = attrs["multiscales"][0]
    axes = [a["name"] if isinstance(a, dict) else a for a in ms.get("axes", ["t", "c", "z", "y", "x"])]
    datasets = ms["datasets"]
    max_side = int(params.get("max_side", 4096))

    level = params.get("level")
    if level is None:
        level = len(datasets) - 1
        for i, ds in enumerate(datasets):
            shape = grp[ds["path"]].shape
            if max(shape[axes.index("y")], shape[axes.index("x")]) <= max_side:
                level = i
                break
    level = int(level)
    if level >= len(datasets):
        raise SkillError(f"level {level} out of range (0..{len(datasets) - 1})")

    arr = grp[datasets[level]["path"]]
    index: list[Any] = []
    for ax in axes:
        if ax == "t":
            index.append(int(params.get("t", 0)))
        elif ax == "z":
            index.append(int(params.get("z", 0)))
        else:
            index.append(slice(None))
    plane = np.asarray(arr[tuple(index)])
    kept = [a for a in axes if a not in ("t", "z")]
    if "c" not in kept:
        plane = plane[np.newaxis]
        kept = ["c", *kept]
    plane = np.moveaxis(plane, [kept.index("c"), kept.index("y"), kept.index("x")], [0, 1, 2])

    channels = attrs.get("omero", {}).get("channels", [])
    names = [c.get("label") or f"Channel {i}" for i, c in enumerate(channels)]
    if len(names) != plane.shape[0]:
        names = [f"Channel {i}" for i in range(plane.shape[0])]

    phys = None
    raw_axes = ms.get("axes", [])
    y_unit = next((a.get("unit") for a in raw_axes if isinstance(a, dict) and a.get("name") == "y"), None)
    if y_unit in ("micrometer", "µm", "um"):
        for tr in datasets[level].get("coordinateTransformations", []):
            if tr.get("type") == "scale":
                sc = tr["scale"]
                phys = (float(sc[axes.index("y")]), float(sc[axes.index("x")]))
    ctx.log("read ome-zarr", level=level, shape=list(plane.shape), dtype=str(plane.dtype))
    return {
        "stack": ImageStack(
            data=plane,
            channel_names=names,
            source=ref,
            physical_size_um=phys,
            meta={"format": "ome-zarr", "level": level, "levels": len(datasets), "axes": axes},
        )
    }
