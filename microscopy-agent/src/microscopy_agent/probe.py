"""Metadata-only image probe (no pixel decode) used at upload time.

Feeds the L0 pixel-budget check and gives the planner / HITL prompts the
channel count and names before any skill runs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import guardrails

MAX_VIDEO_FRAMES = 20_000


def _zarr(path: Path) -> dict[str, Any]:
    import zarr

    grp = zarr.open_group(str(path), mode="r")
    attrs = dict(grp.attrs)
    if "multiscales" not in attrs and "0" in grp:
        grp, attrs = grp["0"], dict(grp["0"].attrs)
    if "multiscales" not in attrs:
        raise guardrails.UploadRejected("no OME-NGFF multiscales metadata found")
    ms = attrs["multiscales"][0]
    axes = [a["name"] if isinstance(a, dict) else a for a in ms.get("axes", ["t", "c", "z", "y", "x"])]
    shapes = [tuple(grp[d["path"]].shape) for d in ms["datasets"]]
    full = shapes[0]
    n_c = full[axes.index("c")] if "c" in axes else 1
    names = [c.get("label", "") for c in attrs.get("omero", {}).get("channels", [])]
    return {
        "width": int(full[axes.index("x")]),
        "height": int(full[axes.index("y")]),
        "channels": int(n_c),
        "channel_names": names if len(names) == n_c else [f"Channel {i}" for i in range(n_c)],
        "levels": len(shapes),
        "dtype": str(grp[ms["datasets"][0]["path"]].dtype),
        "smallest_plane": shapes[-1][-2:],
    }


def _ome_channel_names(ome_xml: str) -> list[str]:
    import xml.etree.ElementTree as ET

    try:
        root = ET.fromstring(ome_xml)
    except ET.ParseError:
        return []
    return [
        c.get("Name") or c.get("ID") or f"Channel {i}"
        for i, c in enumerate(e for e in root.iter() if e.tag.rsplit("}", 1)[-1] == "Channel")
    ]


def _tiff(path: Path) -> dict[str, Any]:
    import tifffile

    with tifffile.TiffFile(str(path)) as tf:
        s = tf.series[0]
        levels = s.levels if getattr(s, "levels", None) else [s]
        ax, shape = s.axes, s.shape
        n_c = shape[ax.index("C")] if "C" in ax else (shape[ax.index("S")] if "S" in ax else 1)
        names = _ome_channel_names(tf.ome_metadata) if tf.ome_metadata else []
        last = levels[-1]
        return {
            "width": int(shape[ax.index("X")]),
            "height": int(shape[ax.index("Y")]),
            "channels": int(n_c),
            "channel_names": names if len(names) == n_c else [f"Channel {i}" for i in range(n_c)],
            "levels": len(levels),
            "timepoints": next((int(shape[ax.index(a)]) for a in "TIQ" if a in ax and (a == "T" or "Z" not in ax)), 1),
            "dtype": str(s.dtype),
            "smallest_plane": (last.shape[last.axes.index("Y")], last.shape[last.axes.index("X")]),
        }


def _raster(path: Path) -> dict[str, Any]:
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None  # we enforce our own limit below, before decoding
    with Image.open(path) as im:  # lazy: reads the header only
        w, h = im.size
        bands = len(im.getbands())
    return {
        "width": w,
        "height": h,
        "channels": bands,
        "channel_names": list("RGBA"[:bands]) if bands > 1 else ["Gray"],
        "levels": 1,
        "dtype": "uint8",
        "smallest_plane": (h, w),
    }


def _dicom(path: Path) -> dict[str, Any]:
    from . import metadata

    ds = metadata.read_dicom_header(path)
    metadata.check_dicom_scope(ds)
    g = metadata.dicom_geometry(ds)
    return {
        "width": g["width"],
        "height": g["height"],
        "channels": g["spp"] if g["spp"] == 3 else g["planes"],
        "channel_names": g["channel_names"],
        "levels": 1,
        "dtype": g["dtype"],
        "modality": str(getattr(ds, "Modality", "") or ""),
        "smallest_plane": (g["height"], g["width"]),
    }


def _video(path: Path) -> dict[str, Any]:
    """Container header only (no frame decode): size, frame count, frame rate."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise guardrails.UploadRejected("video could not be opened (unsupported codec or corrupt file)")
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    finally:
        cap.release()
    if w <= 0 or h <= 0:
        raise guardrails.UploadRejected("video has no readable frames")
    if frames > MAX_VIDEO_FRAMES:
        raise guardrails.UploadRejected(f"video too long ({frames} frames > {MAX_VIDEO_FRAMES})")
    return {
        "width": w,
        "height": h,
        "channels": 1,  # analysed as grey fluorescence intensity
        "channel_names": ["Intensity"],
        "levels": 1,
        "timepoints": frames,
        "frame_interval_s": round(1.0 / fps, 6) if 0 < fps < 10000 else None,
        "dtype": "uint8",
        "smallest_plane": (h, w),
    }


def probe(path: Path, fmt: str) -> dict[str, Any]:
    if fmt == "dicom":
        info = _dicom(path)
    elif fmt == "video":
        info = _video(path)
    elif fmt == "ome-zarr":
        info = _zarr(path)
    elif fmt in ("ome-tiff", "tiff"):
        info = _tiff(path)
    elif fmt in ("png", "jpeg"):
        info = _raster(path)
    else:
        raise guardrails.UploadRejected(f"unsupported format {fmt}")
    # Pyramids are read at a level <= max_side, so budget the smallest plane;
    # flat images are decoded at full size.
    guardrails.check_pixels(tuple(info.pop("smallest_plane")))
    info["channel_names"] = [guardrails.quote_untrusted(n, 48).strip('"') for n in info["channel_names"][:64]]
    return info
