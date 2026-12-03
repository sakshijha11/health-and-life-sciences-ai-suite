"""Calcium-imaging traces skill (ITEP-96795, ITEP-96808): ROIs -> dF/F traces -> transient detection.

Reads multi-frame TIFF / OME-TIFF or an MP4 / AVI video; ROIs from classical watershed or StarDist (OpenVINO);
writes an annotated video (MP4 download + animated WebP preview).
"""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.signal import find_peaks

from microscopy_agent import metadata, models
from microscopy_agent.imaging import percentile_stretch
from microscopy_agent.ports import Report
from microscopy_agent.registry import SkillContext, SkillError, SkillUnavailable

MAX_VOXELS = 400_000_000
PREVIEW_FRAMES, PREVIEW_SIDE = 120, 384  # animated WebP shown inline in the UI


def _load_video(path: Any) -> tuple[np.ndarray, float | None, dict[str, Any]]:
    """MP4 / AVI -> (T, Y, X) float32 grey intensity, frame interval from the container frame rate."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SkillError("video could not be opened (unsupported codec or corrupt file)")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames: list[np.ndarray] = []
    voxels = 0
    try:
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr.ndim == 3 else fr
            voxels += g.size
            if voxels > MAX_VOXELS:
                raise SkillError(f"video too large (> {MAX_VOXELS} voxels)")
            frames.append(g)
    finally:
        cap.release()
    if not frames:
        raise SkillError("video has no decodable frames")
    dt = 1.0 / fps if 0 < fps < 10000 else None
    return np.stack(frames).astype(np.float32), dt, {}


def _load(path: Any, channel: int) -> tuple[np.ndarray, float | None, dict[str, Any]]:
    """-> (T, Y, X) float32 movie, frame interval (s) if known, instrument metadata."""
    import tifffile

    with tifffile.TiffFile(str(path)) as tf:
        s = tf.series[0]
        axes, shape = s.axes, s.shape
        if int(np.prod(shape)) > MAX_VOXELS:
            raise SkillError(f"time series too large ({int(np.prod(shape))} voxels > {MAX_VOXELS})")
        data = s.asarray()
        ome = tf.ome_metadata
    for ax in ("I", "Q"):  # plain multi-page TIFFs label the frame axis I or Q
        if ax in axes and "T" not in axes:
            axes = axes.replace(ax, "T")
    if "T" not in axes:
        raise SkillError("not a time series: the file has no T (time / frame) axis")
    for ax, idx in (("C", channel), ("S", channel), ("Z", 0)):
        if ax in axes:
            if idx >= data.shape[axes.index(ax)]:
                raise SkillError(f"channel {idx} out of range")
            data = np.take(data, idx, axis=axes.index(ax))
            axes = axes.replace(ax, "")
    if set(axes) != {"T", "Y", "X"}:
        raise SkillError(f"unsupported axes '{s.axes}'")
    data = np.moveaxis(data, [axes.index("T"), axes.index("Y"), axes.index("X")], [0, 1, 2]).astype(np.float32)
    dt = None
    if ome:
        import xml.etree.ElementTree as ET

        try:
            px = next(e for e in ET.fromstring(ome).iter() if e.tag.rsplit("}", 1)[-1] == "Pixels")
            if px.get("TimeIncrement"):
                dt = float(px.get("TimeIncrement"))
                if (px.get("TimeIncrementUnit") or "s") == "ms":
                    dt /= 1000.0
        except (ET.ParseError, StopIteration, ValueError):
            pass
    return data, dt, metadata.ome_instrument(ome)


def _rois(movie: np.ndarray, min_area: int, max_area: int) -> np.ndarray:
    from skimage.filters import threshold_otsu
    from skimage.segmentation import watershed

    med = np.median(movie, axis=0)
    act = np.percentile(movie, 99, axis=0) - med  # where fluorescence rises above baseline
    mean = movie.mean(axis=0)
    score = percentile_stretch(ndi.gaussian_filter(act, 1.0)).astype(np.float32) + 0.5 * percentile_stretch(
        ndi.gaussian_filter(mean, 1.0)).astype(np.float32)
    fg = score > threshold_otsu(score)
    fg = ndi.binary_fill_holes(ndi.binary_opening(fg, iterations=1))
    dist = ndi.distance_transform_edt(fg)
    from skimage.feature import peak_local_max

    lab0, _ = ndi.label(fg)
    pk = peak_local_max(dist, min_distance=4, labels=lab0, exclude_border=False)
    markers = np.zeros(fg.shape, np.int32)
    markers[tuple(pk.T)] = np.arange(1, len(pk) + 1)
    lab = watershed(-dist, markers, mask=fg)
    areas = np.bincount(lab.ravel())
    keep = np.zeros(len(areas), bool)
    keep[1:] = (areas[1:] >= min_area) & (areas[1:] <= max_area)
    lab[~keep[lab]] = 0
    out, _ = ndi.label(lab > 0) if lab.max() == 0 else (lab, None)
    # renumber 1..n
    ids = np.unique(out)
    ids = ids[ids > 0]
    remap = np.zeros(out.max() + 1, np.int32)
    remap[ids] = np.arange(1, len(ids) + 1)
    return remap[out]


def _rois_stardist(movie: np.ndarray, min_area: int, max_area: int) -> np.ndarray:
    """StarDist 2D_versatile_fluo (OpenVINO) on the mean projection: every cell, firing or not."""
    entry = models.resolve("segmenter", "stardist_fluo")
    if entry is None:
        raise SkillUnavailable("StarDist IR not found (models.yaml segmenter.stardist_fluo)")
    src = Path(__file__).resolve().parents[2] / "stardist-segmentation" / "scripts" / "stardist_seg.py"
    spec = importlib.util.spec_from_file_location("_stardist_seg_for_calcium", src)
    sd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sd)  # type: ignore[union-attr]
    net, _ = models.compiled(str(entry.path), "CPU")
    prob, dist = sd.predict(net, sd._normalise(movie.mean(axis=0)))
    lab = np.zeros(movie.shape[1:], np.int32)
    n = 0
    for mask, _p, (x0, y0) in sd.polygons_nms(prob, dist, float(entry.extra.get("prob_thresh", 0.479)),
                                              float(entry.extra.get("nms_thresh", 0.3))):
        a = int(mask.sum())
        if min_area <= a <= max_area:
            n += 1
            region = lab[y0:y0 + mask.shape[0], x0:x0 + mask.shape[1]]
            region[mask & (region == 0)] = n
    return lab


def _annotated_video(movie: np.ndarray, lab: np.ndarray, events: list[np.ndarray], dt: float | None,
                     out_dir: Path) -> dict[str, str]:
    """Per-frame overlay: ROI outlines red while firing (event frame .. +5), green active, blue silent."""
    import cv2

    t, h, w = movie.shape
    lo, hi = np.percentile(movie[:: max(1, t // 50)], (1.0, 99.8))
    scale = 2 if max(h, w) < 384 else 1
    firing = np.zeros((len(events), t), bool)
    for i, e in enumerate(events):
        for f in e:
            firing[i, f:min(t, f + 6)] = True
    contours = []
    for i in range(len(events)):
        m = cv2.resize((lab == i + 1).astype(np.uint8), (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours.append(cs)
    size = (w * scale, h * scale)
    vw = cv2.VideoWriter(str(out_dir / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 1.0 / dt if dt else 10.0, size)
    step = max(1, -(-t // PREVIEW_FRAMES))
    pv = PREVIEW_SIDE / max(size)
    preview: list[Image.Image] = []
    try:
        for k in range(t):
            g = np.clip((movie[k] - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
            fr = cv2.cvtColor(cv2.resize(g, size, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
            for i, cs in enumerate(contours):
                col = (40, 40, 255) if firing[i, k] else (80, 200, 80) if len(events[i]) else (255, 150, 60)
                cv2.drawContours(fr, cs, -1, col, 2 if firing[i, k] else 1)
            stamp = f"t = {k * dt:.2f} s" if dt else f"frame {k}"
            cv2.putText(fr, f"{stamp}  firing {int(firing[:, k].sum())}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 255, 255), 1, cv2.LINE_AA)
            vw.write(fr)
            if k % step == 0:
                im = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
                if pv < 1:
                    im = im.resize((int(size[0] * pv), int(size[1] * pv)), Image.NEAREST)
                preview.append(im)
    finally:
        vw.release()
    ms = int(1000 * (dt or 0.1) * step)
    preview[0].save(out_dir / "overlay.webp", save_all=True, append_images=preview[1:], duration=max(ms, 40),
                    loop=0, quality=70)
    return {"video": "overlay.mp4", "preview": "overlay.webp"}


def _dff(trace: np.ndarray, window: int) -> np.ndarray:
    w = max(5, min(window, len(trace)))
    f0 = ndi.percentile_filter(trace, 20, size=w, mode="nearest")
    f0 = np.maximum(f0, 1e-6 + 0.01 * max(float(np.median(trace)), 1.0))
    return (trace - f0) / f0


def _plot(dff: np.ndarray, events: list[np.ndarray], path: Any, max_rows: int = 40) -> None:
    """Stacked dF/F traces with event ticks (PIL only, no matplotlib)."""
    n, t = dff.shape
    rows = min(n, max_rows)
    rh, w, pad = 28, 900, 40
    img = Image.new("RGB", (w + pad, rows * rh + 30), "white")
    d = ImageDraw.Draw(img)
    scale = (w - 10) / max(t - 1, 1)
    for i in range(rows):
        y0 = 20 + i * rh + rh - 4
        tr = dff[i]
        amp = max(float(np.percentile(tr, 99.5)), 0.2)
        pts = [(pad + k * scale, y0 - (rh - 6) * float(np.clip(v / amp, -0.2, 1.0))) for k, v in enumerate(tr)]
        d.line(pts, fill=(30, 90, 200), width=1)
        for e in events[i]:
            d.line([(pad + e * scale, y0 + 2), (pad + e * scale, y0 - rh + 8)], fill=(220, 40, 40), width=1)
        d.text((2, y0 - rh + 8), f"{i + 1}", fill="black")
    d.text((pad, 2), f"dF/F per ROI (first {rows} of {n}); red = detected events; x = frame 0..{t - 1}", fill="black")
    img.save(path)


def run(inputs: dict[str, Any], params: dict[str, Any], ctx: SkillContext) -> dict[str, Any]:
    ref = inputs["image"]
    if ref.format == "video":
        movie, dt_meta, instrument = _load_video(ref.path)
    else:
        movie, dt_meta, instrument = _load(ref.path, int(params.get("channel", 0)))
    dt = float(params["frame_interval_s"]) if params.get("frame_interval_s") else dt_meta
    t, h, w = movie.shape
    checks: list[dict[str, str]] = []

    def add(code: str, level: str, msg: str) -> None:
        checks.append({"code": code, "level": level, "message": msg})

    if t < 20:
        add("short_series", "poor", f"Only {t} frames: too short for reliable transient detection (need >= 20).")
    roi_backend = str(params.get("roi_backend", "classical"))
    roi_args = (int(params.get("min_area_px", 20)), int(params.get("max_area_px", 5000)))
    lab = _rois_stardist(movie, *roi_args) if roi_backend == "stardist" else _rois(movie, *roi_args)
    n = int(lab.max())
    idx = np.arange(1, n + 1)
    flat = movie.reshape(t, -1)
    lab_flat = lab.ravel()
    counts = np.bincount(lab_flat, minlength=n + 1)[1:].astype(np.float64)
    raw = np.stack([np.bincount(lab_flat, weights=flat[k], minlength=n + 1)[1:] for k in range(t)], axis=1) / np.maximum(counts, 1)[:, None]
    dff = np.stack([_dff(raw[i], int(params.get("baseline_window", 50))) for i in range(n)]) if n else np.zeros((0, t))
    k_sigma, min_dff, gap = float(params.get("k_sigma", 4)), float(params.get("min_dff", 0.1)), int(params.get("min_gap", 3))
    events, amps = [], []
    for i in range(n):
        tr = dff[i]
        noise = 1.4826 * float(np.median(np.abs(np.diff(tr)))) / np.sqrt(2) or 1e-3
        pk, props = find_peaks(tr, prominence=max(k_sigma * noise, min_dff), distance=gap)
        events.append(pk)
        amps.append(tr[pk] if len(pk) else np.array([]))
    n_ev = np.array([len(e) for e in events])
    active = int((n_ev > 0).sum())
    # synchrony: an event is synchronous if >= 25 % of the other active ROIs fire within +-1 frame
    sync_hits, total = 0, int(n_ev.sum())
    if active > 1:
        onehot = np.zeros((n, t + 2), bool)
        for i, e in enumerate(events):
            onehot[i, e + 1] = True
        near = onehot[:, :-2] | onehot[:, 1:-1] | onehot[:, 2:]
        per_frame = near.sum(axis=0)
        for i, e in enumerate(events):
            for f in e:
                if per_frame[f] - 1 >= 0.25 * (active - 1):
                    sync_hits += 1
    synchrony = sync_hits / total if total else 0.0
    if n == 0:
        add("no_objects", "poor", "No cells / ROIs found in the time series.")
    elif active == 0:
        add("no_events", "warn", "No calcium transients above the noise threshold in any ROI.")
    if dt is None:
        add("no_frame_interval", "info", "Frame interval unknown (no OME TimeIncrement): rates are per frame, not per second.")
    add("demo_grade", "info", "Demo-grade analysis: no motion correction or neuropil subtraction. Research use only.")

    out_dir = ctx.run_dir / "report"
    out_dir.mkdir(parents=True, exist_ok=True)
    objs = ndi.find_objects(lab)
    dur = (t * dt) if dt else float(t)
    rows = []
    for i in range(n):
        sl = objs[i]
        rate = len(events[i]) / dur
        rows.append({"instance": i, "x1": sl[1].start, "y1": sl[0].start, "x2": sl[1].stop, "y2": sl[0].stop,
                     "area_px": int(counts[i]), "label": "active" if len(events[i]) else "silent",
                     "n_events": int(len(events[i])), "event_frames": ";".join(str(int(f)) for f in events[i]),
                     f"rate_{'hz' if dt else 'per_frame'}": round(rate, 5),
                     "median_peak_dff": round(float(np.median(amps[i])), 4) if len(amps[i]) else "",
                     "baseline_raw": round(float(np.percentile(raw[i], 20)), 2)})
    fields = list(rows[0]) if rows else ["instance"]
    with open(out_dir / "cells.csv", "w", newline="", encoding="utf-8") as fh:
        wtr = csv.DictWriter(fh, fieldnames=fields)
        wtr.writeheader()
        wtr.writerows(rows)
    with open(out_dir / "traces.csv", "w", newline="", encoding="utf-8") as fh:
        wtr = csv.writer(fh)
        wtr.writerow(["frame", "time_s" if dt else "time_frames", *[f"roi_{i}" for i in idx]])
        for k in range(t):
            wtr.writerow([k, round(k * dt, 4) if dt else k, *[round(float(v), 5) for v in dff[:, k]]])
    with open(out_dir / "events.csv", "w", newline="", encoding="utf-8") as fh:
        wtr = csv.writer(fh)
        wtr.writerow(["roi", "frame", "time", "peak_dff"])
        for i, e in enumerate(events):
            for f in e:
                wtr.writerow([i, int(f), round(f * dt, 4) if dt else int(f), round(float(dff[i, f]), 5)])
    _plot(dff, events, out_dir / "traces.png")
    base = percentile_stretch(movie.mean(axis=0))
    ov = Image.fromarray(np.stack([base] * 3, -1))
    dr = ImageDraw.Draw(ov)
    for r in rows:
        dr.rectangle([r["x1"], r["y1"], r["x2"] - 1, r["y2"] - 1], outline=(255, 60, 60) if r["n_events"] else (90, 160, 255))
        dr.text((r["x1"], max(0, r["y1"] - 10)), str(r["instance"] + 1), fill=(255, 255, 0))
    ov.save(out_dir / "overlay.png")
    video_files = _annotated_video(movie, lab, events, dt, out_dir) if params.get("video_out", True) and n else {}

    rates = [len(e) / dur for e in events]
    level = "poor" if any(c["level"] == "poor" for c in checks) else "warn" if any(c["level"] == "warn" for c in checks) else "ok"
    summary = {
        "object_type": "CalciumROIs",
        "model": "calcium-traces (" + ("StarDist OpenVINO ROIs" if roi_backend == "stardist" else "watershed ROIs")
                 + " + percentile dF/F + find_peaks)",
        "source_format": ref.format,
        "count": n,
        "per_class": {"active": active, "silent": n - active},
        "median_area_px": round(float(np.median(counts)), 1) if n else None,
        "image_size": [w, h],
        "raw_dtype": "float32 traces from native intensities",
        "calcium": {
            "frames": t, "frame_interval_s": dt, "active": active, "silent": n - active, "events_total": total,
            "median_events_per_roi": float(np.median(n_ev)) if n else 0.0,
            "median_rate_hz": round(float(np.median(rates)), 4) if (n and dt) else None,
            "median_amplitude_dff": round(float(np.median(np.concatenate(amps))), 3) if total else None,
            "synchrony": round(synchrony, 3),
        },
        "quality": {"level": level, "checks": checks},
        "disclaimer": "Research use only. Not for clinical diagnosis.",
    }
    if instrument:
        summary["instrument"] = instrument
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    ctx.log("calcium traces", rois=n, active=active, events=total, frames=t)
    return {"report": Report(out_dir=out_dir,
                             files={"csv": "cells.csv", "traces": "traces.csv", "events": "events.csv", "plot": "traces.png",
                                    "overlay": "overlay.png", **video_files, "summary": "summary.json"},
                             summary_data=summary)}
