---
name: cell-segmentation
description: Produce one instance mask per detected cell (crop-local COCO RLE) from a TileSet and Detections. Backends - geti_sam (Geti SAM) and maskrcnn_swint (MaskRCNN-SwinT) when configured, otherwise the interim classical per-box Otsu segmenter. Use whenever masks, areas, shapes or per-cell intensities are needed.
license: Apache-2.0
metadata:
  category: "segmentation"
---

# Cell segmentation

Second model step of the HCI DAG (crop ROIs -> segment -> apply mask).

## Backends (`backend`)
- `auto` (default): first configured of `geti_sam`, `maskrcnn_swint`; else `otsu`.
- `geti_sam` / `maskrcnn_swint`: production models via `models.yaml` (pending).
- `otsu`: per-box Otsu foreground, largest component kept (interim).

## Parameters
`box_padding_px` (2): context added around each box before segmenting.

## Output
`instances: Instances` — each item has `bbox_xyxy_px`, `class_id`,
`confidence`, `area_px`, `mask_rle` (crop-local) and `mask_origin` `[x0, y0]`.
