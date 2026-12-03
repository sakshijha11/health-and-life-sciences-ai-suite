---
name: dicom-reader
description: Read a DICOM microscopy image (VL Whole Slide Microscopy, VL Microscopic, Secondary Capture; modality SM / GM / OT) into a native-bit-depth multi-channel 2D plane stack with instrument metadata. Use whenever the input image format is dicom. Radiology modalities (CT, MR, US, X-ray) are rejected at upload.
license: Apache-2.0
metadata:
  tickets: "ITEP-96790"
  category: "reader"
---

# DICOM reader

Reads one DICOM file (one resolution level of a WSI series, or a single
microscopy frame) with `pydicom`.

- Tiled WSI frames (`TotalPixelMatrixRows/Columns`, TILED_FULL or per-frame
  `PlanePositionSlideSequence`) are assembled into the full plane.
- Multi-optical-path (fluorescence) files give one channel per optical path;
  RGB (`SamplesPerPixel = 3`) gives R, G, B. MONOCHROME1 is inverted.
- Pixel spacing (mm) comes from the shared functional groups or `PixelSpacing`
  and is returned in µm.

## Parameters
- `max_side` (default 4096): block-mean downsample larger planes (pixel size is
  scaled to match).

## Output
`stack: ImageStack` — `(C, Y, X)` at native bit depth; `meta.instrument`
holds modality, SOP class, manufacturer / model, software, optical paths
(illumination wavelength, objective power and NA), photometric
interpretation, bits stored and transfer syntax.

## Privacy
Patient / institution tags (PatientName, PatientID, AccessionNumber, …) are
never read into the stack. If present, only their *names* are listed in
`meta.instrument.phi_tags_present` so the UI can warn that the file is not
de-identified.
