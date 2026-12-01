---
name: standard-image-reader
description: Read a standard 8-bit PNG or JPEG image (e.g. an exported RGB microscopy snapshot) into a 3-channel plane stack. Use only when the input image format is png or jpeg; prefer the OME readers for scientific data.
license: Apache-2.0
metadata:
  category: "reader"
---

# Standard image reader

Loads PNG/JPEG as an `(3, Y, X)` uint8 stack named R, G, B. Exported RGB
snapshots have already lost native bit depth, so intensity measurements are
relative only.

## Output
`stack: ImageStack`
