---
name: image-inspect
description: Inspect a loaded microscopy image without running any model - dimensions, bit depth, channel names, per-channel intensity statistics, pixel size, and a suggested channel-to-RGB mapping (highest-signal channels). Optionally asks the local vision-language model (Qwen2.5-VL via OVMS) to describe the RGB preview. Use for questions about image metadata/content and to help choose a channel mapping.
license: Apache-2.0
metadata:
  tickets: "ITEP-96808"
  category: "inspection"
---

# Image inspect

## Parameters
- `describe` (false): send a downscaled RGB preview to the local VLM and add
  its description (`vlm_description`). Ignored when no LLM endpoint is set.
- `max_channels` (64): cap on per-channel statistics.

## Output
`inspection: InspectionReport` with `channels`, `dtype`, `shape`,
`channel_stats`, `suggested_mapping` (`{"strategy":"rgb","channels":[...]}`).
