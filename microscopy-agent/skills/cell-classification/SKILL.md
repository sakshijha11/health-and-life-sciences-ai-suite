---
name: cell-classification
description: Classify each segmented cell. With named marker channels (CD3, CD20, CD68, PanCK, Ki-67, ...) it assigns phenotypes (T/B cell, macrophage, epithelial, marker-negative) from per-cell marker positivity on the raw stack, with multi-label attributes (Ki-67+ = proliferating) and a lineage hierarchy. Without marker names it assigns shape classes only (small-cell, cell, elongated, cluster), which are not cell types. Backend geti_resnet (Geti ResNet, ITEP-96798) when configured.
license: Apache-2.0
metadata:
  tickets: "ITEP-96798,ITEP-96793,ITEP-96792"
  category: "classification"
---

# Cell classification

Final model step of the HCI DAG ("Geti ResNet classification").

## Backends (`backend`)
- `auto` (default): `geti_resnet` if configured, else `markers` when the image has named marker
  channels, else `morphology`.
- `geti_resnet`: Geti-exported classifier IR on the masked crop (pending).
- `resnet`: open stand-in for ITEP-96798. ResNet-18 trained on MedMNIST BloodMNIST (Acevedo et al.
  2020, CC BY 4.0) by `tools/train_resnet_bloodmnist.py`; 8 classes basophil, eosinophil,
  erythroblast, immature_granulocyte, lymphocyte, monocyte, neutrophil, platelet. Each cell is a
  square context crop of `crop_scale` (1.5) x the box side, resized to 64 px; labels and
  normalisation come from the IR's `model_info`. Top probability below `min_score` (0.5) ->
  `unknown`; `top3` is kept per cell. Test accuracy 98.0 %, 90 % on pipeline-detected boxes.
  **Peripheral blood smears only**: there is no mature red-cell class and other labs' stains
  shift predictions, so use it when the user asks for ResNet or blood / white-cell typing.
  Research use, not a diagnostic device.
- `gstreamer`: the configured classifier model (`geti_resnet`, else `resnet`) executed by a DL Streamer
  `gvaattachroi ! gvaclassify` pipeline. The skill still builds the square crops and applies softmax,
  `unknown` and `top3`. Also enabled for `resnet` globally by `MICRO_ENGINE=gstreamer`; falls back to the
  in-process path when DL Streamer is unavailable.
- `markers`: per-cell mean raw intensity of each known marker channel; a cell is positive when it is
  above the marker's threshold (Otsu on log intensities over all cells, or `thresholds` override).
  A marker whose positive/negative medians differ by less than `min_ratio` is reported as
  uninformative. Phenotype = most specific rule whose markers are all positive
  (CD3+CD8+ cytotoxic T, CD3+CD4+ helper T, CD3+ T, CD20+/CD19+ B, CD68+/CD163+ macrophage,
  PanCK+ epithelial, CD31+ endothelial, CD45+ immune, else marker-negative). Cells positive for two
  lineages get the stronger one and `ambiguous: true`. State markers (Ki-67) become attributes.
- `morphology` (alias `rules`): shape classes - `elongated` (aspect >= 1.8 or <= 0.55),
  `cluster` (fill >= 0.6 and area >= `cluster_area_px`), `small-cell` (area < `small_area_px`),
  else `cell`. These are NOT cell types.

The output `info` holds the mode, class definitions and the marker thresholds, so every label
can be traced back to a rule.

## 16-bit (ITEP-96793)
`mean_intensity_raw` is measured on the raw stack (native dtype) under the
mask for the mapped channels, so quantitative values survive the RGB view.

## Output
`classified: ClassifiedInstances`
