# Copyright © 2026 Intel Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Typed ports passed between skills.

Skills declare input/output ports by type name (see each skill's
references/contract.json). The validator only connects ports whose types
match, which is what makes automatic composition safe.

Large payloads (pixel arrays, masks) never travel through ADK events: the
executor keeps them in an ArtifactStore and events carry only `summary()`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# Port type names (the contract vocabulary).
IMAGE_REF = "ImageRef"
IMAGE_STACK = "ImageStack"
TILE_SET = "TileSet"
DETECTIONS = "Detections"
INSTANCES = "Instances"
CLASSIFIED = "ClassifiedInstances"
MEASUREMENTS = "MeasurementTable"
REPORT = "Report"
INSPECTION = "InspectionReport"

PORT_TYPES = (
    IMAGE_REF,
    IMAGE_STACK,
    TILE_SET,
    DETECTIONS,
    INSTANCES,
    CLASSIFIED,
    MEASUREMENTS,
    REPORT,
    INSPECTION,
)

# Types a downstream port accepting the key type will also accept
# (a classified instance set is still an instance set, etc.).
SUBTYPES: dict[str, tuple[str, ...]] = {
    DETECTIONS: (DETECTIONS, INSTANCES, CLASSIFIED),
    INSTANCES: (INSTANCES, CLASSIFIED),
}


def is_compatible(produced: str, accepted: list[str] | tuple[str, ...]) -> bool:
    for acc in accepted:
        if produced == acc or produced in SUBTYPES.get(acc, ()):
            return True
    return False


@dataclass
class ImageRef:
    path: Path
    format: str  # ome-zarr | ome-tiff | tiff | png | jpeg
    kind: str = IMAGE_REF

    def summary(self) -> dict[str, Any]:
        return {"type": self.kind, "format": self.format, "name": self.path.name}


@dataclass
class ImageStack:
    """One 2D plane per channel at native bit depth: data shape (C, Y, X)."""

    data: np.ndarray
    channel_names: list[str]
    source: ImageRef
    physical_size_um: tuple[float, float] | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    kind: str = IMAGE_STACK

    @property
    def bit_depth(self) -> int:
        return int(self.data.dtype.itemsize * 8)

    def summary(self) -> dict[str, Any]:
        c, h, w = self.data.shape
        return {
            "type": self.kind,
            "channels": c,
            "height": h,
            "width": w,
            "dtype": str(self.data.dtype),
            "channel_names": self.channel_names[:32],
            "physical_size_um": self.physical_size_um,
            **{k: v for k, v in self.meta.items() if isinstance(v, (int, float, str, list))},
        }


@dataclass
class TileSet:
    """8-bit RGB view for models + raw stack (native bit depth) for measurement."""

    rgb: np.ndarray  # (H, W, 3) uint8
    stack: ImageStack  # raw planes aligned with rgb
    tiles: list[tuple[int, int, int, int]]  # x0, y0, x1, y1
    channel_mapping: dict[str, Any]
    kind: str = TILE_SET

    def summary(self) -> dict[str, Any]:
        h, w = self.rgb.shape[:2]
        return {
            "type": self.kind,
            "width": w,
            "height": h,
            "num_tiles": len(self.tiles),
            "channel_mapping": self.channel_mapping,
            "raw_dtype": str(self.stack.data.dtype),
        }


@dataclass
class Detections:
    items: list[dict[str, Any]]  # bbox_xyxy_px, class_id, confidence
    model: str
    image_size: tuple[int, int]  # (W, H)
    kind: str = DETECTIONS

    def summary(self) -> dict[str, Any]:
        return {"type": self.kind, "count": len(self.items), "model": self.model}


@dataclass
class Instances:
    """Detections plus crop-local COCO RLE masks (mask_origin = [x0, y0])."""

    items: list[dict[str, Any]]
    model: str
    image_size: tuple[int, int]
    kind: str = INSTANCES

    def summary(self) -> dict[str, Any]:
        areas = [i["area_px"] for i in self.items]
        return {
            "type": self.kind,
            "count": len(self.items),
            "model": self.model,
            "mean_area_px": round(float(np.mean(areas)), 1) if areas else 0.0,
        }


@dataclass
class ClassifiedInstances(Instances):
    classes: dict[str, str] = field(default_factory=dict)
    info: dict[str, Any] = field(default_factory=dict)  # mode, class definitions, marker thresholds
    kind: str = CLASSIFIED

    def summary(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for it in self.items:
            counts[it["label"]] = counts.get(it["label"], 0) + 1
        return {"type": self.kind, "count": len(self.items), "model": self.model, "per_class": counts,
                "mode": self.info.get("mode")}


@dataclass
class MeasurementTable:
    rows: list[dict[str, Any]]
    columns: list[str]
    kind: str = MEASUREMENTS

    def summary(self) -> dict[str, Any]:
        return {"type": self.kind, "rows": len(self.rows), "columns": self.columns}


@dataclass
class Report:
    out_dir: Path
    files: dict[str, str]  # logical name -> file name inside out_dir
    summary_data: dict[str, Any]
    kind: str = REPORT

    def summary(self) -> dict[str, Any]:
        return {"type": self.kind, "files": self.files, **self.summary_data}


@dataclass
class InspectionReport:
    data: dict[str, Any]
    kind: str = INSPECTION

    def summary(self) -> dict[str, Any]:
        return {"type": self.kind, **self.data}
