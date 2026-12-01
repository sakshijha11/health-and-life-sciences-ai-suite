---
name: cell-classification
description: Classify each segmented cell. With named marker channels (CD3, CD20, CD68, PanCK, Ki-67, ...) it assigns phenotypes (T/B cell, macrophage, epithelial, marker-negative) from per-cell marker positivity on the raw stack, with multi-label attributes (Ki-67+ = proliferating) and a lineage hierarchy. Without marker names it assigns shape classes only (small-cell, cell, elongated, cluster), which are not cell types. Backend geti_resnet (Geti ResNet) when configured.
license: Apache-2.0
metadata:
  category: "classification"
---

# Cell classification

Final model step of the HCI DAG ("Geti ResNet classification").

## Backends (`backend`)
- `auto` (default): `geti_resnet` if configured, else `markers` when the image has named marker
  channels, else `morphology`.
- `geti_resnet`: Geti-exported classifier IR on the masked crop (pending).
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

## 16-bit
`mean_intensity_raw` is measured on the raw stack (native dtype) under the
mask for the mapped channels, so quantitative values survive the RGB view.

## Output
`classified: ClassifiedInstances`
