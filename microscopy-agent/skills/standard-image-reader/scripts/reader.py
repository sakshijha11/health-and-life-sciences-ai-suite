# Copyright © 2026 Intel Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PNG/JPEG reader skill."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from microscopy_agent.ports import ImageStack
from microscopy_agent.registry import SkillContext


def run(inputs: dict[str, Any], params: dict[str, Any], ctx: SkillContext) -> dict[str, Any]:
    ref = inputs["image"]
    with Image.open(ref.path) as im:
        rgb = np.asarray(im.convert("RGB"))
    data = np.ascontiguousarray(np.moveaxis(rgb, -1, 0))
    ctx.log("read standard image", shape=list(data.shape))
    return {
        "stack": ImageStack(
            data=data,
            channel_names=["R", "G", "B"],
            source=ref,
            meta={"format": ref.format, "note": "8-bit RGB export; relative intensity only"},
        )
    }
