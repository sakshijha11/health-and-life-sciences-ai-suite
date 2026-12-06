---
name: cell-detection
description: Detect cells/nuclei in a preprocessed microscopy TileSet and return pixel xyxy boxes with confidences. Backends - geti (Geti-trained RF-DETR OpenVINO IR, when configured), rfdetr (interim COCO RF-DETR OpenVINO IR, tiled, latency/wiring demo only) gstreamer (the same detector executed by a DL Streamer gvadetect pipeline, opt-in; also enabled globally with MICRO_ENGINE=gstreamer, falls back to the in-process path when DL Streamer is unavailable) and classical (Otsu + watershed, interim default). Use for counting cells or as the first model step before segmentation.
license: Apache-2.0
metadata:
  tickets: "ITEP-96794"
  category: "detection"
---

# Cell detection

First model step of the HCI DAG (ITEP-96794: "D-FINE-M / RF-DETR detection").

## Backends (`backend`)
- `auto` (default): `geti` if a Geti detector is configured in `models.yaml`,
  otherwise `classical`.
- `geti`: Geti-exported OpenVINO IR (FP16, embedded pre/post-processing
  metadata). Run per tile, boxes merged with NMS.
- `rfdetr`: interim COCO-pretrained RF-DETR base IR `[1,3,560,560]` -> `dets
  [1,300,4]`, `labels [1,300,91]`. COCO classes are not cells — use only to
  demonstrate wiring/latency until the domain model is delivered.
- `classical`: Gaussian smoothing + Otsu foreground + distance-transform
  watershed split of touching nuclei. Works on any fluorescence image.

## Parameters
`threshold` (0.5), `min_area_px` (30), `max_area_px` (50000),
`min_distance_px` (5, watershed seed spacing), `merge_neck_ratio` (0.95: neighbouring watershed regions are merged when the neck between them is nearly as wide as the thinner one, so elongated cells stay whole while touching round nuclei stay split), `nms_iou` (0.5).

## Output
`detections: Detections` — boxes in global pixel xyxy of the TileSet RGB view.
