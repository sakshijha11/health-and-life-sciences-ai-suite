---
name: morphology-measure
description: Measure per-cell morphology (area, perimeter, eccentricity, solidity, major/minor axis, circularity, physical area in square microns when pixel size is known) and per-channel mean intensity at native bit depth for every segmented instance, returning a measurement table. Open alternative to ImageJ MorphoLibJ for ITEP-96801.
license: Apache-2.0
metadata:
  tickets: "ITEP-96801"
  category: "measurement"
---

# Morphology measurement

scikit-image `regionprops` on each crop-local mask (BSD licence), standing in
for ImageJ MorphoLibJ + Cell-TypeAnalyzer while their licensing (GPL) is
reviewed. Intensities are read from the raw stack at native bit depth.

## Parameters
`channels`: list of channel indices or names to measure (default: all, capped
at 64).

## Output
`table: MeasurementTable` — one row per instance.
