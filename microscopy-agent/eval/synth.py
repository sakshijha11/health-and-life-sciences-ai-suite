"""Synthetic images with known ground truth for the end-to-end eval (eval/run_e2e.py).

Every image is written next to a `<name>.gt.json` file holding the true cells
(centre, radius, phenotype, states), so results can be checked object by object
and the same files can be uploaded in the UI for manual testing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage as ndi

MULTIPLEX_CHANNELS = ["DAPI", "CD3", "CD8", "CD20", "CD68", "Ki-67"]
# phenotype -> markers that are positive (DAPI is on every cell)
PHENOTYPE_MARKERS = {
    "Cytotoxic T cell": ("CD3", "CD8"),
    "T cell": ("CD3",),
    "B cell": ("CD20",),
    "Macrophage": ("CD68",),
    "Marker-negative": (),
}


def _place(rng: np.random.Generator, n: int, h: int, w: int, rmin: int, rmax: int, gap: int = 4) -> list[tuple[int, int, int]]:
    """Non-overlapping discs (cy, cx, r) by rejection sampling."""
    out: list[tuple[int, int, int]] = []
    for _ in range(n * 200):
        if len(out) == n:
            break
        r = int(rng.integers(rmin, rmax + 1))
        cy, cx = int(rng.integers(r + 6, h - r - 6)), int(rng.integers(r + 6, w - r - 6))
        if all((cy - y) ** 2 + (cx - x) ** 2 >= (r + q + gap) ** 2 for y, x, q in out):
            out.append((cy, cx, r))
    return out


def _disc(shape: tuple[int, int], cy: int, cx: int, r: float) -> np.ndarray:
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def _finish(img: np.ndarray, rng: np.random.Generator, noise: float, blur: float = 1.0) -> np.ndarray:
    img = ndi.gaussian_filter(img, blur)
    return img + rng.normal(0, noise, img.shape)


def _cells_gt(cells: list[tuple[int, int, int]], **extra: Any) -> list[dict[str, Any]]:
    return [{"cx": cx, "cy": cy, "r": r, "area_px": int(round(np.pi * r * r)), **extra} for cy, cx, r in cells]


def _write_gt(path: Path, gt: dict[str, Any]) -> None:
    path.with_name(path.name + ".gt.json").write_text(json.dumps(gt, indent=1), encoding="utf-8")


def nuclei_png(out: Path, dark_on_light: bool = False, seed: int = 1, n: int = 60) -> dict[str, Any]:
    from PIL import Image

    rng = np.random.default_rng(seed)
    h = w = 512
    cells = _place(rng, n, h, w, 7, 11)
    img = np.zeros((h, w), np.float32)
    for cy, cx, r in cells:
        img[_disc((h, w), cy, cx, r)] = rng.uniform(0.6, 1.0)
    img = _finish(img, rng, 0.03)
    img = 1.0 - img * 0.7 if dark_on_light else 0.08 + img * 0.8
    g = np.clip(img * 255, 0, 255).astype(np.uint8)
    Image.fromarray(np.stack([g, g, g], -1)).save(out)
    return {"kind": "nuclei", "cells": _cells_gt(cells)}


def shapes_png(out: Path, seed: int = 2) -> dict[str, Any]:
    """Round cells plus clearly elongated ones (aspect >= 2.5) -> morphology classes."""
    from PIL import Image

    rng = np.random.default_rng(seed)
    h = w = 512
    slots = _place(rng, 50, h, w, 14, 14, gap=6)
    img = np.zeros((h, w), np.float32)
    yy, xx = np.mgrid[:h, :w]
    cells = []
    for i, (cy, cx, _) in enumerate(slots):
        if i % 5 < 2:  # 40 % elongated, axis-aligned so the bbox aspect is unambiguous
            a, b = 14, 5
            horiz = bool(rng.integers(0, 2))
            ax, by = (a, b) if horiz else (b, a)
            m = ((xx - cx) / ax) ** 2 + ((yy - cy) / by) ** 2 <= 1
            cells.append({"cx": cx, "cy": cy, "r": a, "shape": "elongated", "area_px": int(m.sum())})
        else:
            r = int(rng.integers(8, 11))
            m = _disc((h, w), cy, cx, r)
            cells.append({"cx": cx, "cy": cy, "r": r, "shape": "round", "area_px": int(m.sum())})
        img[m] = rng.uniform(0.7, 1.0)
    g = np.clip((0.06 + _finish(img, rng, 0.02) * 0.85) * 255, 0, 255).astype(np.uint8)
    Image.fromarray(np.stack([g, g, g], -1)).save(out)
    return {"kind": "shapes", "cells": cells}


def gray16_tiff(out: Path, seed: int = 3) -> dict[str, Any]:
    """Single-channel 16-bit TIFF with dim nuclei (exercises bit-depth handling)."""
    import tifffile

    rng = np.random.default_rng(seed)
    h = w = 400
    cells = _place(rng, 45, h, w, 6, 10)
    img = np.zeros((h, w), np.float32)
    for cy, cx, r in cells:
        img[_disc((h, w), cy, cx, r)] = rng.uniform(600, 1400)
    img = np.clip(_finish(img, rng, 25) + 120, 0, 65535).astype(np.uint16)
    tifffile.imwrite(out, img)
    return {"kind": "nuclei", "cells": _cells_gt(cells)}


def multiplex(seed: int = 4, n: int = 90, h: int = 512, w: int = 512) -> tuple[np.ndarray, dict[str, Any]]:
    """6-channel 16-bit multiplex: DAPI nucleus + whole-cell marker stains with known phenotypes.

    Marker brightness varies per cell (log-normal), negatives carry a dim non-specific background,
    and every channel has noise, so thresholds have to be learned from the data.
    """
    rng = np.random.default_rng(seed)
    cells = _place(rng, n, h, w, 7, 10, gap=8)
    names = list(PHENOTYPE_MARKERS)
    data = np.zeros((len(MULTIPLEX_CHANNELS), h, w), np.float32)
    gt = []
    for i, (cy, cx, r) in enumerate(cells):
        pheno = names[i % len(names)]
        prolif = bool(rng.random() < 0.3)
        nuc = _disc((h, w), cy, cx, r)
        body = _disc((h, w), cy, cx, r + 2)
        data[0][nuc] = rng.uniform(2500, 4000)
        pos = set(PHENOTYPE_MARKERS[pheno]) | ({"Ki-67"} if prolif else set())
        for c, name in enumerate(MULTIPLEX_CHANNELS[1:], start=1):
            if name in pos:
                level = float(np.clip(rng.lognormal(np.log(1800), 0.35), 700, 5000))
                data[c][nuc if name == "Ki-67" else body] = level
            else:
                data[c][body] = rng.uniform(0, 120)  # non-specific
        gt.append({"cx": cx, "cy": cy, "r": r, "area_px": int(nuc.sum()), "phenotype": pheno, "states": ["proliferating"] if prolif else []})
    for c in range(data.shape[0]):
        data[c] = _finish(data[c], rng, 30) + rng.uniform(150, 300)
    return np.clip(data, 0, 65535).astype(np.uint16), {"kind": "multiplex", "channels": MULTIPLEX_CHANNELS, "cells": gt}


def multiplex_ometiff(out: Path) -> dict[str, Any]:
    import tifffile

    data, gt = multiplex()
    tifffile.imwrite(out, data, ome=True, metadata={"axes": "CYX", "Channel": {"Name": MULTIPLEX_CHANNELS}})
    return gt


def multiplex_zarr(out: Path) -> dict[str, Any]:
    """Same tissue as the OME-TIFF, written as OME-NGFF 0.4 (2 pyramid levels) + a .zip for upload."""
    import shutil

    import zarr

    data, gt = multiplex()
    if out.exists():
        shutil.rmtree(out)
    root = zarr.open_group(str(out), mode="w")
    levels = [data, data[:, ::2, ::2]]
    for i, lv in enumerate(levels):
        root.create_dataset(str(i), data=lv, chunks=(1, 256, 256))
    root.attrs["multiscales"] = [
        {
            "version": "0.4",
            "axes": [{"name": "c", "type": "channel"}, {"name": "y", "type": "space", "unit": "micrometer"},
                     {"name": "x", "type": "space", "unit": "micrometer"}],
            "datasets": [{"path": str(i), "coordinateTransformations": [{"type": "scale", "scale": [1.0, 0.5 * 2**i, 0.5 * 2**i]}]}
                         for i in range(len(levels))],
        }
    ]
    root.attrs["omero"] = {"channels": [{"label": c} for c in MULTIPLEX_CHANNELS]}
    shutil.make_archive(str(out.with_suffix("")), "zip", out.parent, out.name)
    return gt


def touching_png(out: Path, seed: int = 6) -> dict[str, Any]:
    """Pairs of overlapping nuclei (centre distance 1.5-1.8 r): watershed must split them."""
    from PIL import Image

    rng = np.random.default_rng(seed)
    h = w = 512
    img = np.zeros((h, w), np.float32)
    cells = []
    for gy in range(40, h - 30, 64):
        for gx in range(40, w - 50, 64):
            r = int(rng.integers(7, 11))
            k = int(rng.integers(1, 3))
            ang = rng.uniform(0, np.pi)
            d = rng.uniform(1.5, 1.8) * r
            for j in range(k):
                cy, cx = int(round(gy + j * d * np.sin(ang))), int(round(gx + j * d * np.cos(ang)))
                img[_disc((h, w), cy, cx, r)] = rng.uniform(0.6, 1.0)
                cells.append({"cx": cx, "cy": cy, "r": r, "area_px": int(round(np.pi * r * r)), "touching": k > 1})
    g = np.clip((0.08 + _finish(img, rng, 0.03) * 0.8) * 255, 0, 255).astype(np.uint8)
    Image.fromarray(np.stack([g, g, g], -1)).save(out)
    return {"kind": "nuclei", "cells": cells}


def noise_png(out: Path, seed: int = 5) -> dict[str, Any]:
    from PIL import Image

    g = np.random.default_rng(seed).integers(0, 256, (384, 384), dtype=np.uint8)
    Image.fromarray(np.stack([g, g, g], -1)).save(out)
    return {"kind": "noise", "cells": []}


def empty_png(out: Path) -> dict[str, Any]:
    from PIL import Image

    Image.fromarray(np.full((256, 256, 3), 12, np.uint8)).save(out)
    return {"kind": "empty", "cells": []}


def _dicom_base(modality: str, sop_class: str) -> Any:
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = sop_class
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID, ds.SOPInstanceUID = sop_class, meta.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID, ds.SeriesInstanceUID = generate_uid(), generate_uid()
    ds.Modality = modality
    ds.Manufacturer, ds.ManufacturerModelName, ds.SoftwareVersions = "SynthScope", "WSI-1000", "1.0"
    ds.PatientName, ds.PatientID = "Synthetic^Test", "SYN-0001"  # exercises the PHI warning
    return ds


def multiplex_dicom(out: Path) -> dict[str, Any]:
    """Same multiplex tissue as a tiled VL Whole Slide Microscopy file: 6 optical paths x 2x2 tiles of 256 px."""
    data, gt = multiplex()
    c, h, w = data.shape
    tile = 256
    ds = _dicom_base("SM", "1.2.840.10008.5.1.4.1.1.77.1.6")
    from pydicom.dataset import Dataset

    ds.ImageType = ["ORIGINAL", "PRIMARY", "VOLUME", "NONE"]
    ds.Rows = ds.Columns = tile
    ds.TotalPixelMatrixRows, ds.TotalPixelMatrixColumns = h, w
    ds.DimensionOrganizationType = "TILED_FULL"
    frames = [data[k, y:y + tile, x:x + tile] for k in range(c) for y in range(0, h, tile) for x in range(0, w, tile)]
    ds.NumberOfFrames = len(frames)
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
    pm, shared = Dataset(), Dataset()
    pm.PixelSpacing = [0.0005, 0.0005]  # mm -> 0.5 um
    shared.PixelMeasuresSequence = [pm]
    ds.SharedFunctionalGroupsSequence = [shared]
    waves = [405, 488, 532, 594, 647, 750]
    paths = []
    for i, name in enumerate(MULTIPLEX_CHANNELS):
        p = Dataset()
        p.OpticalPathIdentifier, p.OpticalPathDescription = str(i + 1), name
        p.IlluminationWaveLength = float(waves[i])
        p.ObjectiveLensPower, p.ObjectiveLensNumericalAperture = 20, 0.75
        paths.append(p)
    ds.OpticalPathSequence = paths
    ds.NumberOfOpticalPaths = len(paths)
    sd = Dataset()
    sd.SpecimenShortDescription = "synthetic tonsil-like multiplex"
    ds.SpecimenDescriptionSequence = [sd]
    ds.PixelData = np.stack(frames).astype("<u2").tobytes()
    ds.save_as(out, enforce_file_format=True)
    return gt


def ct_dicom(out: Path) -> dict[str, Any]:
    """A radiology (CT) slice: must be rejected at upload."""
    ds = _dicom_base("CT", "1.2.840.10008.5.1.4.1.1.2")
    ds.Rows = ds.Columns = 64
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 12, 11, 0
    ds.PixelData = np.zeros((64, 64), "<u2").tobytes()
    ds.save_as(out, enforce_file_format=True)
    return {"kind": "reject", "cells": []}


def calcium_movie(seed: int = 7, t: int = 200, h: int = 256, w: int = 256, n: int = 24) -> tuple[np.ndarray, dict[str, Any]]:
    """GCaMP-like time-lapse (T, Y, X uint16): ~70 % of cells fire at known frames (instant rise, tau = 8 frames decay),
    one synchronous burst at frame 120, slow photobleaching, background and shot-like noise."""
    rng = np.random.default_rng(seed)
    cells = _place(rng, n, h, w, 6, 9, gap=6)
    tt = np.arange(t)
    bleach = np.exp(-tt / 900.0)
    movie = np.full((t, h, w), 100.0, np.float32)
    gt = []
    sync = set(rng.choice(len(cells), size=len(cells) // 3, replace=False).tolist())
    for i, (cy, cx, r) in enumerate(cells):
        active = rng.random() < 0.7 or i in sync
        ev: list[int] = []
        if active and t > 140:
            k = int(rng.integers(2, 6))
            for _ in range(k * 50):
                if len(ev) == k:
                    break
                f = int(rng.integers(5, t - 15))
                if all(abs(f - e) >= 15 for e in ev) and abs(f - 120) >= 15:
                    ev.append(f)
            if i in sync:
                ev.append(120)
            ev.sort()
        f0 = rng.uniform(300, 600)
        dff = np.zeros(t)
        for f in ev:
            dff[f:] += rng.uniform(0.6, 1.5) * np.exp(-(tt[f:] - f) / 8.0)
        m = _disc((h, w), cy, cx, r)
        movie[:, m] += (f0 * (1 + dff) * bleach)[:, None]
        gt.append({"cx": cx, "cy": cy, "r": r, "area_px": int(m.sum()), "activity": "active" if ev else "silent", "events": ev})
    movie = ndi.gaussian_filter(movie, (0, 1.0, 1.0))
    movie += rng.normal(0, 1, movie.shape) * np.sqrt(movie) * 0.8
    return np.clip(movie, 0, 65535).astype(np.uint16), {"kind": "calcium", "frame_interval_s": 0.1, "cells": gt}


def calcium_ometiff(out: Path) -> dict[str, Any]:
    import tifffile

    data, gt = calcium_movie()
    tifffile.imwrite(out, data, ome=True, metadata={"axes": "TYX", "TimeIncrement": 0.1, "TimeIncrementUnit": "s",
                                                   "Channel": {"Name": ["GCaMP6s"]}})
    return gt


def calcium_video(out: Path) -> dict[str, Any]:
    """Same GCaMP movie as an 8-bit MP4 at 10 fps (camera / screen-recording style export, lossy mp4v)."""
    import cv2

    data, gt = calcium_movie()
    lo, hi = np.percentile(data, (0.5, 99.9))
    u8 = np.clip((data.astype(np.float32) - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (u8.shape[2], u8.shape[1]))
    for fr in u8:
        vw.write(cv2.cvtColor(fr, cv2.COLOR_GRAY2BGR))
    vw.release()
    return gt


def calcium_short_tif(out: Path) -> dict[str, Any]:
    """Only 12 frames, plain TIFF (no frame interval): must be flagged as too short."""
    import tifffile

    data, gt = calcium_movie(seed=8, t=12)
    tifffile.imwrite(out, data)
    return {**gt, "frame_interval_s": None}


BUILDERS = {
    "nuclei.png": nuclei_png,
    "nuclei_dark_on_light.png": lambda p: nuclei_png(p, dark_on_light=True, seed=11),
    "shapes.png": shapes_png,
    "touching.png": touching_png,
    "nuclei16.tif": gray16_tiff,
    "multiplex.ome.tif": multiplex_ometiff,
    "multiplex.ome.zarr": multiplex_zarr,
    "multiplex_wsi.dcm": multiplex_dicom,
    "ct_slice.dcm": ct_dicom,
    "calcium.ome.tif": calcium_ometiff,
    "calcium.mp4": calcium_video,
    "calcium_short.tif": calcium_short_tif,
    "noise.png": noise_png,
    "empty.png": empty_png,
}


def build(out_dir: Path) -> dict[str, tuple[Path, dict[str, Any]]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {}
    for name, fn in BUILDERS.items():
        p = out_dir / name
        gt = fn(p)
        _write_gt(p, gt)
        res[name] = (p, gt)
    return res


if __name__ == "__main__":
    import sys

    d = Path(sys.argv[1] if len(sys.argv) > 1 else "var/e2e_images")
    for k, (p, gt) in build(d).items():
        print(f"{k:<28} {len(gt['cells']):>4} cells  -> {p}")
