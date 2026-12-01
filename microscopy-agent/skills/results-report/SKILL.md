---
name: results-report
description: Build the final per-cell dataframe (CSV), a marked-up overlay image (boxes, masks and class labels) and a JSON summary (counts, per-class counts, mean morphology) from detections, instances or classified instances, optionally joined with a morphology measurement table. Always the last step of an analysis pipeline.
license: Apache-2.0
metadata:
  category: "report"
---

# Results report

Produces the deliverables of the HCI DAG demo: "dataframe + marked-up image".

## Inputs
- `tiles` (TileSet), `objects` (Detections | Instances | ClassifiedInstances),
  optional `measurements` (MeasurementTable, joined on instance index).

## Parameters
`overlay_max_side` (2048): overlay is downscaled to this size; `draw_masks`
(true).

## Output
`report: Report` with files `cells.csv`, `overlay.png`, `summary.json` and
`annotations.coco.json` (COCO instances: polygons from masks, else boxes; one category
per class label) for import into Geti as an annotation dataset.
