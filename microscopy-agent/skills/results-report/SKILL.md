---
name: results-report
description: Build the final per-cell dataframe (CSV), a marked-up overlay image (boxes, masks and class labels) and a JSON summary (counts, per-class counts, mean morphology) from detections, instances or classified instances, optionally joined with a morphology measurement table. Always the last step of an analysis pipeline.
license: Apache-2.0
metadata:
  tickets: "ITEP-96794, ITEP-96791, ITEP-96792"
  category: "report"
---

# Results report

Produces the deliverables of the HCI DAG demo: "dataframe + marked-up image".

## Inputs
- `tiles` (TileSet), `objects` (Detections | Instances | ClassifiedInstances),
  optional `measurements` (MeasurementTable, joined on instance index).

## Parameters
`overlay_max_side` (2048): overlay is downscaled to this size; `draw_masks`
(true); `geti_export` (true).

Configurable dataset export (ITEP-96791/96792), set from an explicit "export ..."
clause in the request, e.g. "export only T cells with channels DAPI and CD3
including lineage and measurements":
- `export_classes`: keep cells whose label, any lineage level or any state matches
  (case-insensitive, plural tolerant; "t cell" keeps Helper and Cytotoxic T cells).
- `export_channels`: channel names (case-insensitive) or indices written to
  `raw/<stem>.ome.tif` in the Geti zip; unknown channels are skipped with a warning.
- `export_attributes`: subset of `lineage`, `positive_markers`, `states`,
  `ambiguous`, `score`, `measurements` (joined measurement features). Default:
  the first four.

The filter applies to `annotations.coco.json` and `geti_dataset.zip` only;
`cells.csv` and the counts always cover every cell. The applied filter is recorded
in `summary.json` (`export`) and in the COCO `info.export`.

## Output
`report: Report` with files `cells.csv`, `overlay.png`, `summary.json` and
`annotations.coco.json` (COCO instances: polygons from masks, else boxes; one category
per class label) for import into Geti as an annotation dataset (ITEP-96791).
