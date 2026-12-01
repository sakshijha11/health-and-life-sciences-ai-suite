---
name: geti-hci-dag
description: Run the complete Geti High-Content-Imaging DAG as one skill - read OME image, preprocess/tile, detect, segment, classify, measure morphology and report - returning the dataframe and marked-up image. Use when the user asks for the full/standard HCI analysis or "the Geti HCI pipeline" in one step; for custom subsets compose the individual skills instead.
license: Apache-2.0
metadata:
  category: "composite"
---

# Geti HCI DAG (monolithic skill)

Fixed sub-pipeline:

`reader (by format) -> opencv-preprocess -> cell-detection -> cell-segmentation
-> cell-classification -> morphology-measure -> results-report`

Each step uses its interim model until the Geti models are configured in
`models.yaml`; the sub-plan is validated and executed by the same runtime as
composed plans, so audit/benchmark data is identical.

## Parameters
`channel_mapping` (same as opencv-preprocess), `tile_size` (640),
`detection_backend` (auto), `measure` (true).

## Output
`report: Report`
