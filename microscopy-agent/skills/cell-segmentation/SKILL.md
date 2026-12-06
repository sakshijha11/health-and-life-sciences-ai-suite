---
name: cell-segmentation
description: Produce one instance mask per detected cell (crop-local COCO RLE) from a TileSet and Detections. Backends - microsam (open micro-sam vit_b_lm, box-prompted SAM for light microscopy, OpenVINO), geti_sam (Geti SAM, ITEP-96797) and maskrcnn_swint (MaskRCNN-SwinT, ITEP-96796) when configured, otherwise the interim classical per-box Otsu segmenter. Use whenever masks, areas, shapes or per-cell intensities are needed; use microsam when the user asks for SAM / segment-anything.
license: Apache-2.0
metadata:
  tickets: "ITEP-96796,ITEP-96797"
  category: "segmentation"
---

# Cell segmentation

Second model step of the HCI DAG (crop ROIs -> segment -> apply mask).

## Backends (`backend`)
- `auto` (default): first configured of `geti_sam`, `maskrcnn_swint` (or a `models.yaml` segmenter
  with `auto: true`); else `otsu`.
- `microsam`: open-source stand-in for Geti SAM (ITEP-96797). micro-sam `vit_b_lm`
  (Archit et al., Nature Methods 2025; weights CC BY 4.0, Zenodo 11103798) converted to two
  OpenVINO IRs by `tools/convert_microsam.py` (image encoder FP16 + box-prompt mask decoder).
  The image is cut into 1024 px windows (128 px overlap); each window is encoded once and all
  detection boxes whose centre falls in it are decoded in batches of 64. Masks are thresholded
  logits (> 0) and each item gets `mask_score` (SAM predicted IoU). CPU cost is dominated by the
  encoder (~6 s per window on a 16-thread Xeon/Core; GPU via `MICRO_DEVICE`).
  Validation vs the published micro-sam test case: mask IoU 0.97 / 0.94.
- `gstreamer`: `microsam` with the image encoder executed by a DL Streamer `gvainference` pipeline (opt-in;
  `MICRO_ENGINE=gstreamer` does the same for `microsam`). The embedding is identical (max abs diff 1e-6); the box
  decoder and mask post-processing stay in the agent. Falls back to the in-process encoder if DL Streamer is
  unavailable (explicit `backend: gstreamer` raises `SkillUnavailable` instead, so the executor falls back).
- `geti_sam` / `maskrcnn_swint`: production models via `models.yaml` (pending).
- `otsu`: per-box Otsu foreground, largest component kept (interim).

Mask quality depends on the boxes: SAM segments what it is prompted with, so a detector that
fragments or misses cells (e.g. the classical detector on blood smears) limits the result.

## Parameters
`box_padding_px` (2): context added around each box before segmenting.

## Output
`instances: Instances` — each item has `bbox_xyxy_px`, `class_id`,
`confidence`, `area_px`, `mask_rle` (crop-local) and `mask_origin` `[x0, y0]`.
