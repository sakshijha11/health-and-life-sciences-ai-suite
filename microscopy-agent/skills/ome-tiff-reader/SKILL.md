---
name: ome-tiff-reader
description: Read an OME-TIFF or plain multi-page/multi-channel TIFF microscopy image into a native-bit-depth multi-channel 2D plane stack. Use whenever the input image format is ome-tiff or tiff. Parses OME-XML for channel names and physical pixel size and selects series, pyramid level, timepoint and z-plane.
license: Apache-2.0
metadata:
  tickets: "ITEP-96804"
  category: "reader"
---

# OME-TIFF reader

Reads one 2D plane per channel from an OME-TIFF (or plain TIFF) file at native
bit depth (8/16/32-bit kept as-is) so quantitative intensity is preserved.

## When to use
- The uploaded image format is `ome-tiff` or `tiff`.

## Parameters
- `series` (int, default 0), `level` (int, optional; auto by `max_side`),
  `max_side` (default 4096), `t`, `z` (default 0).

## Output
`stack: ImageStack` — shape `(C, Y, X)`; channel names and
`PhysicalSizeX/Y` (µm) from OME-XML when present.

## Notes
- RGB(A) photometric TIFFs are returned as 3 (or 4) channels.
