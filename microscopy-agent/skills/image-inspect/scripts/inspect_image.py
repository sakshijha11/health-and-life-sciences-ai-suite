# Copyright © 2026 Intel Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Image-inspect skill: metadata + channel statistics (+ optional local VLM description)."""

from __future__ import annotations

from typing import Any

import numpy as np

from microscopy_agent import llm
from microscopy_agent.imaging import percentile_stretch
from microscopy_agent.ports import ImageStack, InspectionReport
from microscopy_agent.registry import SkillContext


def run(inputs: dict[str, Any], params: dict[str, Any], ctx: SkillContext) -> dict[str, Any]:
    st: ImageStack = inputs["stack"]
    c, h, w = st.data.shape
    cap = int(params.get("max_channels", 64))
    sub = st.data[:, :: max(1, h // 512), :: max(1, w // 512)].astype(np.float32)
    stats = []
    for i in range(min(c, cap)):
        p = sub[i]
        p1, p50, p99 = np.percentile(p, (1, 50, 99))
        stats.append(
            {
                "index": i,
                "name": st.channel_names[i],
                "min": float(p.min()),
                "max": float(p.max()),
                "mean": round(float(p.mean()), 3),
                "p1": float(p1),
                "p50": float(p50),
                "p99": float(p99),
                "signal": round(float(p99 - p50), 3),
            }
        )
    ranked = sorted(stats, key=lambda s: -s["signal"])
    top = [s["name"] for s in ranked[:3]]
    suggestion = (
        {"strategy": "auto"} if c <= 3 else {"strategy": "rgb", "channels": top + top[:1] * (3 - len(top))}
    )
    data: dict[str, Any] = {
        "shape": [c, h, w],
        "dtype": str(st.data.dtype),
        "bit_depth": st.bit_depth,
        "channels": c,
        "channel_names": st.channel_names[:cap],
        "physical_size_um": st.physical_size_um,
        "format": st.meta.get("format"),
        "pyramid_level": st.meta.get("level"),
        "instrument": st.meta.get("instrument") or {},
        "channel_stats": stats,
        "suggested_mapping": suggestion,
    }
    if params.get("describe") and not llm.served(llm.SETTINGS.vlm_model):
        data["vlm_description"] = "unavailable: no vision-language model is served"
    elif params.get("describe"):
        idx = [st.channel_names.index(n) for n in suggestion.get("channels", st.channel_names[:3])][:3]
        while len(idx) < 3:
            idx.append(idx[-1])
        preview = np.stack([percentile_stretch(sub[i]) for i in idx], axis=-1)
        try:
            data["vlm_description"] = llm.describe_image(
                preview,
                "This is a fluorescence/multiplexed microscopy image preview. Describe the visible "
                "tissue/cell structures, density and image quality in 3 short sentences. "
                "Do not give any diagnosis.",
            )
        except llm.LlmError as exc:
            data["vlm_description"] = f"unavailable: {exc}"
    ctx.log("inspected", channels=c, dtype=str(st.data.dtype))
    return {"inspection": InspectionReport(data=data)}
