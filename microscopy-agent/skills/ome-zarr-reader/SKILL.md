---
name: ome-zarr-reader
description: Read an OME-Zarr (OME-NGFF v0.4, incl. bioformats2raw layout) microscopy image into a native-bit-depth multi-channel 2D plane stack. Use whenever the input image format is ome-zarr. Selects series, pyramid level, timepoint and z-plane; keeps all channels lossless.
license: Apache-2.0
metadata:
  tickets: "ITEP-96803"
  category: "reader"
---

# OME-Zarr reader

Reads one 2D plane per channel from an OME-Zarr image without any lossy
conversion (dtype, channel count and channel labels are preserved), so later
steps can measure intensity at native bit depth (ITEP-96793).

## When to use
- The uploaded image format is `ome-zarr` (a `.zarr` directory or `.zarr.zip`).

## Parameters
- `series` (int, default 0): series index for bioformats2raw layouts.
- `level` (int, optional): multiscale pyramid level. If omitted, the finest
  level whose plane fits `max_side` is chosen automatically.
- `max_side` (int, default 4096): auto-level upper bound on width/height.
- `t`, `z` (int, default 0): timepoint and z-plane.

## Output
`stack: ImageStack` — shape `(C, Y, X)`, channel labels from `omero.channels`,
physical pixel size from the `coordinateTransformations` scale when present.

## Notes
- Plates/wells and time-lapse are read as a single plane per request; loop with
  `t`/`z` for more. NGFF v0.5 (Zarr v3) is not yet supported by this reader.
