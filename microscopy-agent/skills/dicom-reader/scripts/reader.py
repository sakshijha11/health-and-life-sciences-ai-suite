# Copyright © 2026 Intel Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DICOM microscopy reader skill."""

from __future__ import annotations

from typing import Any

import numpy as np

from microscopy_agent import metadata
from microscopy_agent.ports import ImageStack
from microscopy_agent.registry import SkillContext, SkillError


def _frame_positions(ds: Any, g: dict[str, Any]) -> list[tuple[int, int, int]]:
    """(plane, row0, col0) for every frame."""
    tr, tc = g["tile"]
    if not g["tiled"]:
        return [(i, 0, 0) for i in range(g["frames"])]
    per_frame = list(getattr(ds, "PerFrameFunctionalGroupsSequence", []) or [])
    if str(getattr(ds, "DimensionOrganizationType", "")).upper() != "TILED_FULL" and len(per_frame) == g["frames"]:
        out, paths = [], {}
        for f in per_frame:
            pos = f.PlanePositionSlideSequence[0]
            op = getattr(getattr(f, "OpticalPathIdentificationSequence", [None])[0], "OpticalPathIdentifier", "0")
            out.append((paths.setdefault(str(op), len(paths)), int(pos.RowPositionInTotalImagePixelMatrix) - 1,
                        int(pos.ColumnPositionInTotalImagePixelMatrix) - 1))
        return out
    ntc = -(-g["width"] // tc)
    out = []
    for i in range(g["frames"]):
        p, j = divmod(i, g["frames_per_plane"])
        out.append((p, (j // ntc) * tr, (j % ntc) * tc))
    return out


def _downsample(data: np.ndarray, f: int) -> np.ndarray:
    c, h, w = data.shape
    h2, w2 = h // f, w // f
    blk = data[:, : h2 * f, : w2 * f].reshape(c, h2, f, w2, f).mean(axis=(2, 4))
    return blk.astype(data.dtype)


def run(inputs: dict[str, Any], params: dict[str, Any], ctx: SkillContext) -> dict[str, Any]:
    import pydicom

    ref = inputs["image"]
    max_side = int(params.get("max_side", 4096))
    try:
        ds = pydicom.dcmread(str(ref.path))
        metadata.check_dicom_scope(ds)
        pix = ds.pixel_array
    except Exception as exc:  # noqa: BLE001 - surface decoder problems as a skill error
        raise SkillError(f"cannot decode DICOM pixel data: {exc}") from exc

    g = metadata.dicom_geometry(ds)
    frames = pix if g["frames"] > 1 else pix[np.newaxis]
    rgb = g["spp"] == 3
    n_ch = 3 if rgb else g["planes"]
    out = np.zeros((n_ch, g["height"], g["width"]), dtype=frames.dtype)
    for k, (p, r0, c0) in enumerate(_frame_positions(ds, g)):
        tile = frames[k]
        tile = np.moveaxis(tile, -1, 0) if rgb else tile[np.newaxis]
        th, tw = min(tile.shape[1], g["height"] - r0), min(tile.shape[2], g["width"] - c0)
        if th <= 0 or tw <= 0:
            continue
        if rgb:
            out[:, r0:r0 + th, c0:c0 + tw] = tile[:, :th, :tw]
        elif p < n_ch:
            out[p, r0:r0 + th, c0:c0 + tw] = tile[0, :th, :tw]
    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        out = (np.iinfo(out.dtype).max - out) if out.dtype.kind in "ui" else (out.max() - out)

    phys = metadata.dicom_pixel_spacing_um(ds)
    factor = 1
    while max(out.shape[1:]) // factor > max_side:
        factor *= 2
    if factor > 1:
        out = _downsample(out, factor)
        phys = (phys[0] * factor, phys[1] * factor) if phys else None
    inst = metadata.dicom_instrument(ds)
    ctx.log("read dicom", shape=list(out.shape), dtype=str(out.dtype), tiled=g["tiled"], downsample=factor,
            modality=inst.get("modality"))
    return {
        "stack": ImageStack(
            data=np.ascontiguousarray(out),
            channel_names=list(g["channel_names"])[:n_ch],
            source=ref,
            physical_size_um=phys,
            meta={"format": "dicom", "level": 0, "levels": 1, "downsample": factor, "instrument": inst},
        )
    }
