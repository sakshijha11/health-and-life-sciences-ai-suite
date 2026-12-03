---
name: geti-hci-dag
description: Run the complete Geti High-Content-Imaging DAG as one skill - read OME image, preprocess/tile, detect, segment, classify, measure morphology and report - returning the dataframe and marked-up image. Use when the user asks for the full/standard HCI analysis or "the Geti HCI pipeline" in one step; for custom subsets compose the individual skills instead.
license: Apache-2.0
metadata:
  tickets: "ITEP-96799,ITEP-96794"
  category: "composite"
---

# Geti HCI DAG (monolithic skill)

Fixed sub-pipeline (ITEP-96794 DAG):

`reader (by format) -> opencv-preprocess -> cell-detection -> cell-segmentation
-> cell-classification -> morphology-measure -> results-report`

Each step uses its interim model until the Geti models are configured in
`models.yaml`; the sub-plan is validated and executed by the same runtime as
composed plans, so audit/benchmark data is identical.

## Parameters
`channel_mapping` (same as opencv-preprocess), `tile_size` (640),
`detection_backend` (auto), `segmentation_backend` (auto | microsam | otsu),
`classification_backend` (auto | resnet | markers | morphology), `measure` (true).

The open-source stand-ins plug in per node: RF-DETR (detection, ITEP-96795),
micro-sam vit_b_lm (segmentation, ITEP-96797) and ResNet-18 BloodMNIST
(classification, ITEP-96798). The planner sets them from the prompt ("SAM",
"ResNet", "blood smear", "white blood cells").

## Output
`report: Report`
