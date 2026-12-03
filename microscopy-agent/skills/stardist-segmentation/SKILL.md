---
name: stardist-segmentation
description: StarDist star-convex nuclei segmentation on OpenVINO (2D_versatile_fluo). Detects and segments nuclei in one step, no detector needed. Use when the user asks for StarDist or for precise nuclei masks in fluorescence images.
license: Apache-2.0
metadata:
  tickets: "ITEP-96800"
  category: "segmentation"
---

# StarDist segmentation

- Model: bioimage.io `fearless-crab` "StarDist Fluorescence Nuclei Segmentation"
  (2D_versatile_fluo, BSD-3-Clause), TF SavedModel converted to OpenVINO IR by
  `tools/convert_stardist.py` (no TensorFlow at runtime). Registered in
  `models.yaml` as `segmenter.stardist_fluo`.
- Input: the nuclear channel (DAPI / Hoechst / nuc*) at native bit depth when the
  image has one, otherwise the mapped grey view (inverted if objects are dark).
  Per-image 1-99.8 percentile scaling, as in the bioimage.io rdf.
- Inference: 512 px tiles with a 48 px halo, so large images and borders work.
- Post-processing: probability + 32 radial distances -> star-convex polygons ->
  greedy NMS (IoU > `nms_thresh`, default 0.3; `prob_thresh` default 0.479 from
  the model's tuned thresholds).
- Output: `Instances` with crop-local COCO RLE masks, the same contract as
  `cell-segmentation`, so classification / measurement / report work unchanged.
- Limits: trained on fluorescence nuclei; not meant for H&E (a separate
  bioimage.io model, `chatty-frog`, could be added the same way) or for whole-cell
  cytoplasm outlines.
