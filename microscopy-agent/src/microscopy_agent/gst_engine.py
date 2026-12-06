"""Optional DL Streamer / GStreamer inference engine (flag-gated; the in-process OpenVINO flow stays the default).

The agent (planner, executor, guardrails, approval, audit) is unchanged. Only *how a model step runs* can
change: instead of `models.compiled(...)` + hand-written pre/post-processing, the step builds a GStreamer
pipeline and lets DL Streamer do decode -> resize/normalise -> OpenVINO inference -> post-processing.

Select with `MICRO_ENGINE=gstreamer` (default `inprocess`) or per step with `backend: "gstreamer"`.
DL Streamer is used natively when `gst-launch-1.0` has `gvadetect`, otherwise through a local Docker image
(`MICRO_DLSTREAMER_IMAGE`, never pulled automatically). Anything missing raises `GstUnavailable`, which the
skills turn into `SkillUnavailable` so the executor falls back to the existing flow.
"""

from __future__ import annotations

import atexit
import functools
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import APP_ROOT

DEFAULT_IMAGE = "intel/dlstreamer-pipeline-server:2026.3.0-ubuntu24-rc2"
_DEVICE_RE = re.compile(r"^(CPU|GPU(\.\d+)?|NPU|AUTO)$")
_TIMEOUT_S = float(os.environ.get("MICRO_GST_TIMEOUT_S", "300"))


class GstUnavailable(RuntimeError):
    """DL Streamer is not usable on this host (or the pipeline failed): caller falls back to in-process."""


def requested() -> bool:
    return os.environ.get("MICRO_ENGINE", "inprocess").strip().lower() in ("gstreamer", "dlstreamer", "gst")


def status() -> dict[str, Any]:
    """For /api/health: which engine is selected and whether DL Streamer is usable on this host."""
    try:
        rt: str | None = runtime().label
        err = ""
    except GstUnavailable as e:
        rt, err = None, str(e)
    return {"engine": "gstreamer" if requested() else "inprocess", "dlstreamer": rt, "unavailable_reason": err or None}


def _var_dir() -> Path:
    return Path(os.environ.get("MICRO_VAR_DIR", str(APP_ROOT / "var")))


@dataclass(frozen=True)
class Runtime:
    mode: str  # "native" | "docker"
    image: str = ""

    @property
    def label(self) -> str:
        return "DL Streamer (native)" if self.mode == "native" else f"DL Streamer (docker {self.image.split('/')[-1]})"


@functools.lru_cache(maxsize=1)
def runtime() -> Runtime:
    if shutil.which("gst-launch-1.0") and shutil.which("gst-inspect-1.0"):
        r = subprocess.run(["gst-inspect-1.0", "gvadetect"], capture_output=True, timeout=30)
        if r.returncode == 0:
            return Runtime("native")
    image = os.environ.get("MICRO_DLSTREAMER_IMAGE", DEFAULT_IMAGE)
    if shutil.which("docker"):
        r = subprocess.run(["docker", "image", "inspect", image], capture_output=True, timeout=30)
        if r.returncode == 0:
            return Runtime("docker", image)
        raise GstUnavailable(f"DL Streamer image {image!r} not present locally (docker pull it, or set MICRO_DLSTREAMER_IMAGE)")
    raise GstUnavailable("neither native DL Streamer (gst-launch-1.0 + gvadetect) nor docker found")


def tag_model(xml: Path, model_type: str | None = None, input_shape: tuple[int, ...] | None = None) -> Path:
    """IR carrying the `model_info` DL Streamer needs; the original file is never modified.

    DL Streamer reads the converter name, labels, normalisation and *channel order* from `model_info`. Geti IRs
    already carry them and are used as-is. Otherwise a cached copy is written with only the missing keys added:
    `model_type` (+ labels/normalisation) for detectors that lack it, and `color_space=RGB` for any model trained
    on RGB input. Without that, DL Streamer feeds BGR and accuracy silently drops. `input_shape` pins a
    dynamic-shape IR (e.g. the SAM encoder, `[?,?,?,?]`) to a static one: DL Streamer cannot pre-process into
    an unknown size (`resize: inv_scale_x > 0`).
    """
    import openvino as ov

    from . import models

    model = ov.Core().read_model(str(xml))
    have = models._model_info(model)
    want: dict[str, str] = {}
    if model_type and "model_type" not in have:
        n_cls = int(model.outputs[-1].get_partial_shape()[-1].get_length())
        want.update(model_type=model_type, resize_type="standard", mean_values="123.675 116.28 103.53",
                    scale_values="58.395 57.12 57.375", labels=" ".join(f"c{i}" for i in range(n_cls)))
    if "color_space" not in have and "reverse_input_channels" not in have:
        want["color_space"] = "RGB"
    want = {k: v for k, v in want.items() if k not in have}
    if not want and not input_shape:
        return xml
    stamp = hashlib.sha1(f"{xml.resolve()}|{xml.stat().st_mtime_ns}|{xml.stat().st_size}|{sorted(want.items())}|{input_shape}".encode()).hexdigest()[:12]
    out = _var_dir() / "gst_models" / f"{xml.stem}-{stamp}" / "model.xml"
    if out.is_file():
        return out
    for k, v in want.items():
        model.set_rt_info(v, ["model_info", k])
    if input_shape:
        model.reshape(list(input_shape))
    out.parent.mkdir(parents=True, exist_ok=True)
    ov.save_model(model, str(out), compress_to_fp16=False)
    return out


# --- Docker plumbing -------------------------------------------------------------------------------------------
# Only two sub-folders of var/ are mounted into the container (not the audit logs or run artifacts):
#   var/gst_runs   -> /v/gst_runs    (rw)  per-call scratch: input frames, ROI files, JSON results
#   var/gst_models -> /v/gst_models  (ro)  IRs staged for DL Streamer
# so every path handed to a container pipeline is `/v/<path relative to var/>`.
_CONTAINER_LOCK = threading.Lock()
_CONTAINERS: set[str] = set()


def persistent() -> bool:
    return os.environ.get("MICRO_GST_PERSIST", "1") != "0"


def _stop(name: str) -> None:
    subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=60)


def _mounts() -> list[str]:
    var = _var_dir().resolve()
    for sub in ("gst_runs", "gst_models"):
        (var / sub).mkdir(parents=True, exist_ok=True)
    return ["-v", f"{var / 'gst_runs'}:/v/gst_runs", "-v", f"{var / 'gst_models'}:/v/gst_models:ro"]


def _device_args() -> list[str]:
    """`--device /dev/dri` plus the owning groups of the render nodes (the container user is not in them by default)."""
    gids: set[int] = set()
    for node in Path("/dev/dri").glob("*"):
        try:
            gids.add(node.stat().st_gid)
        except OSError:
            continue
    args = ["--device", "/dev/dri"]
    for gid in sorted(gids - {0}):
        args += ["--group-add", str(gid)]
    return args


def _container(rt: Runtime, device: str) -> str:
    """Long-lived, network-less container: `docker exec` per pipeline costs ~0.1 s instead of a `docker run` start."""
    gpu = device.startswith(("GPU", "NPU"))
    name = "micro-gst-" + hashlib.sha1(f"{rt.image}|{_var_dir().resolve()}|{gpu}".encode()).hexdigest()[:8]
    with _CONTAINER_LOCK:
        if name in _CONTAINERS:
            return name
        r = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", name], capture_output=True, text=True, timeout=30)
        if r.stdout.strip() != "true":
            _stop(name)
            cmd = ["docker", "run", "-d", "--name", name, "--network", "none", "--user", f"{os.getuid()}:{os.getgid()}", *_mounts()]
            if gpu:
                cmd += _device_args()
            r = subprocess.run([*cmd, "--entrypoint", "sleep", rt.image, "infinity"], capture_output=True, text=True, timeout=120)
            if r.returncode != 0:
                raise GstUnavailable("could not start the DL Streamer container: " + r.stderr.strip()[-200:])
        atexit.register(_stop, name)
        _CONTAINERS.add(name)
    return name


def _cpath(rt: Runtime, p: Path) -> str:
    """Path as seen by the pipeline."""
    if rt.mode == "native":
        return str(p.resolve())
    return "/v/" + p.resolve().relative_to(_var_dir().resolve()).as_posix()


def _stage(rt: Runtime, xml: Path) -> Path:
    """Make an IR visible to the container by hard-linking (or copying) it under var/gst_models."""
    if rt.mode == "native":
        return xml
    root = (_var_dir() / "gst_models").resolve()
    if root in xml.resolve().parents:
        return xml
    st = xml.stat()
    dest = root / f"{xml.stem}-{hashlib.sha1(f'{xml.resolve()}|{st.st_mtime_ns}|{st.st_size}'.encode()).hexdigest()[:12]}"
    if not (dest / xml.name).is_file():
        dest.mkdir(parents=True, exist_ok=True)
        for src in (xml, xml.with_suffix(".bin")):
            try:
                os.link(src, dest / src.name)
            except OSError:
                shutil.copy2(src, dest / src.name)
    return dest / xml.name


def _prepare_model(rt: Runtime, xml: Path, model_type: str | None = None, input_shape: tuple[int, ...] | None = None) -> Path:
    return _stage(rt, tag_model(xml, model_type, input_shape))


def _run(rt: Runtime, pipeline: str, device: str) -> float:
    """Run one `gst-launch-1.0` pipeline; returns wall time in ms."""
    t0 = time.perf_counter()
    if rt.mode == "native":
        cmd = ["gst-launch-1.0", "-q", *shlex.split(pipeline)]
    elif persistent():
        cmd = ["docker", "exec", _container(rt, device), "bash", "-lc", f"gst-launch-1.0 -q {pipeline}"]
    else:
        cmd = ["docker", "run", "--rm", "--network", "none", "--user", f"{os.getuid()}:{os.getgid()}", *_mounts()]
        if device.startswith(("GPU", "NPU")):
            cmd += _device_args()
        cmd += ["--entrypoint", "bash", rt.image, "-lc", f"gst-launch-1.0 -q {pipeline}"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=_TIMEOUT_S)
    if r.returncode != 0 and persistent() and rt.mode == "docker" and re.search(r"No such container|is not running", r.stderr):
        with _CONTAINER_LOCK:  # container was removed behind our back: start a fresh one once
            _CONTAINERS.clear()
        r = subprocess.run(["docker", "exec", _container(rt, device), "bash", "-lc", f"gst-launch-1.0 -q {pipeline}"],
                           capture_output=True, text=True, timeout=_TIMEOUT_S)
    if r.returncode != 0 or "ERROR" in r.stderr:
        tail = (r.stderr or r.stdout).strip().splitlines()[-3:]
        raise GstUnavailable("GStreamer pipeline failed: " + " | ".join(tail))
    return (time.perf_counter() - t0) * 1000


def detect(tiles: list[np.ndarray], model_xml: Path, model_type: str, threshold: float, device: str = "CPU"
           ) -> tuple[list[list[dict[str, Any]]], dict[str, Any]]:
    """Run `gvadetect` over RGB tiles; returns per-tile detections (normalised xyxy, class_id, confidence).

    Tiles are written losslessly and streamed through one pipeline per distinct tile size, so the model sees
    exactly the pixels the in-process path sees. Frames with no result are kept (`add-empty-results`) so the
    output stays index-aligned with the input.
    """
    device = os.environ.get("MICRO_GST_DEVICE") or device
    if not _DEVICE_RE.match(device):
        raise GstUnavailable(f"unsupported device {device!r}")
    rt = runtime()
    tagged = _prepare_model(rt, model_xml, model_type)
    results: list[list[dict[str, Any]]] = [[] for _ in tiles]
    groups: dict[tuple[int, int], list[int]] = {}
    for i, t in enumerate(tiles):
        groups.setdefault((t.shape[1], t.shape[0]), []).append(i)

    base = _var_dir() / "gst_runs"
    base.mkdir(parents=True, exist_ok=True)
    traces: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        work = Path(tmp)
        data = _cpath(rt, work)
        model_arg = _cpath(rt, tagged)
        for g, (_, idxs) in enumerate(groups.items()):
            for n, i in enumerate(idxs):
                cv2.imwrite(str(work / f"g{g}_{n:05d}.png"), cv2.cvtColor(tiles[i], cv2.COLOR_RGB2BGR))
            out_name = f"g{g}.json"
            pipeline = (
                f"multifilesrc location={data}/g{g}_%05d.png index=0 caps=image/png,framerate=1/1 ! pngdec ! videoconvert ! "
                f"gvadetect model={model_arg} device={device} threshold={threshold:.4f} ! "
                f"gvametaconvert format=json add-empty-results=true ! "
                f"gvametapublish method=file file-path={data}/{out_name} file-format=json ! fakesink"
            )
            ms = _run(rt, pipeline, device)
            traces.append({"pipeline": pipeline.replace(data, "<scratch>").replace(model_arg, "<model>"), "frames": len(idxs), "ms": round(ms, 1)})
            frames = json.loads((work / out_name).read_text() or "[]")
            if len(frames) != len(idxs):
                raise GstUnavailable(f"expected {len(idxs)} frames from pipeline, got {len(frames)}")
            for frame, i in zip(frames, idxs):
                th, tw = tiles[i].shape[:2]
                for obj in frame.get("objects", []):
                    det = obj.get("detection")
                    if not det:
                        continue
                    bb = det["bounding_box"]
                    results[i].append({
                        "bbox_norm": [bb["x_min"], bb["y_min"], bb["x_max"], bb["y_max"]],
                        "class_id": int(det.get("label_id", 0)),
                        "confidence": float(det["confidence"]),
                        "tile_size": (tw, th),
                    })
    return results, {"engine": rt.label, "model": str(model_xml), "traces": traces}


def classify(rgb: np.ndarray, boxes: list[list[float]], model_xml: Path, crop_scale: float, device: str = "CPU"
             ) -> tuple[np.ndarray, dict[str, Any]]:
    """Run `gvaattachroi ! gvaclassify` on square context crops; returns raw logits [N, C] in box order.

    The agent keeps owning the crop rule (a square of `crop_scale` x the longest box side, reflect-padded at the
    border) and hands DL Streamer the ROIs, so only resize + inference move into the pipeline. Logits are returned
    as-is so softmax, the `unknown` threshold and top-3 stay in the skill, identical for both engines.
    """
    import openvino as ov

    device = os.environ.get("MICRO_GST_DEVICE") or device
    if not _DEVICE_RE.match(device):
        raise GstUnavailable(f"unsupported device {device!r}")
    rt = runtime()
    model = ov.Core().read_model(str(model_xml))
    side = int(model.inputs[0].get_partial_shape()[2].get_length())
    n_cls = int(model.outputs[0].get_partial_shape()[-1].get_length())
    if not boxes:
        return np.zeros((0, n_cls), np.float32), {"engine": rt.label, "traces": []}
    pad = max(side, int(crop_scale * max(max(b[2] - b[0], b[3] - b[1]) for b in boxes)))
    padded = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    rois = []
    for x1, y1, x2, y2 in boxes:
        half = max(4.0, crop_scale * max(x2 - x1, y2 - y1) / 2)
        x0, y0 = int(round((x1 + x2) / 2 + pad - half)), int(round((y1 + y2) / 2 + pad - half))
        n = max(2, int(round(2 * half)))
        rois.append({"x": x0, "y": y0, "w": n, "h": n})

    base = _var_dir() / "gst_runs"
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        work = Path(tmp)
        cv2.imwrite(str(work / "frame.png"), cv2.cvtColor(padded, cv2.COLOR_RGB2BGR))
        (work / "rois.json").write_text(json.dumps([{"objects": rois}]))
        data = _cpath(rt, work)
        tagged = _prepare_model(rt, model_xml)
        model_arg = _cpath(rt, tagged)
        pipeline = (
            f"filesrc location={data}/frame.png ! pngdec ! videoconvert ! gvaattachroi file-path={data}/rois.json ! "
            f"gvaclassify model={model_arg} device={device} ! gvametaconvert format=json add-tensor-data=true ! "
            f"gvametapublish method=file file-path={data}/out.json file-format=json ! fakesink"
        )
        ms = _run(rt, pipeline, device)
        frames = json.loads((work / "out.json").read_text() or "[]")
    objs = sorted(frames[0].get("objects", []), key=lambda o: o["region_id"]) if frames else []
    if len(objs) != len(boxes):
        raise GstUnavailable(f"expected {len(boxes)} classified regions, got {len(objs)}")
    logits = np.empty((len(objs), n_cls), np.float32)
    for i, o in enumerate(objs):
        t = next((t for t in o.get("tensors", []) if "data" in t), None)
        if t is None or len(t["data"]) != n_cls:
            raise GstUnavailable("classification tensor missing from pipeline output")
        logits[i] = t["data"]
    return logits, {"engine": rt.label, "model": str(model_xml), "traces": [
        {"pipeline": pipeline.replace(data, "<scratch>").replace(model_arg, "<model>"), "frames": 1, "regions": len(boxes), "ms": round(ms, 1)}]}


_EMBED_BATCH = 4  # frames per pipeline: each 256x64x64 embedding is ~43 MB of JSON text


def embed(images: list[np.ndarray], model_xml: Path, device: str = "CPU") -> tuple[np.ndarray, dict[str, Any]]:
    """Run `gvainference` (no post-processing element) over equal-size RGB images; returns the raw output tensor
    of the model per image, e.g. the SAM image embedding [N, 256, 64, 64].

    For models DL Streamer has no converter for (SAM encoder, ViT backbones) the pipeline still does decode,
    resize/normalise and the OpenVINO inference; the agent keeps the model-specific part (SAM box decoder).
    The model IR is pinned to the image size because DL Streamer needs a static input shape.
    """
    if not _DEVICE_RE.match(device):
        raise GstUnavailable(f"unsupported device {device!r}")
    if not images:
        return np.zeros((0,), np.float32), {"engine": runtime().label, "traces": []}
    h, w = images[0].shape[:2]
    if any(im.shape[:2] != (h, w) or im.dtype != np.uint8 for im in images):
        raise GstUnavailable("embed() needs equal-size uint8 images")
    rt = runtime()
    tagged = _prepare_model(rt, model_xml, input_shape=(1, 3, h, w))
    out: list[np.ndarray] = []
    traces: list[dict[str, Any]] = []
    base = _var_dir() / "gst_runs"
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        work = Path(tmp)
        data, model_arg = _cpath(rt, work), _cpath(rt, tagged)
        for b0 in range(0, len(images), _EMBED_BATCH):
            chunk = images[b0:b0 + _EMBED_BATCH]
            for n, im in enumerate(chunk):
                cv2.imwrite(str(work / f"w{b0}_{n:03d}.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
            pipeline = (
                f"multifilesrc location={data}/w{b0}_%03d.png index=0 caps=image/png,framerate=1/1 ! pngdec ! videoconvert ! "
                f"gvainference model={model_arg} device={device} ! gvametaconvert format=json add-tensor-data=true add-empty-results=true ! "
                f"gvametapublish method=file file-path={data}/o{b0}.json file-format=json ! fakesink"
            )
            ms = _run(rt, pipeline, device)
            frames = json.loads((work / f"o{b0}.json").read_text() or "[]")
            if len(frames) != len(chunk):
                raise GstUnavailable(f"expected {len(chunk)} frames from pipeline, got {len(frames)}")
            for f in frames:
                t = next((t for t in f.get("tensors", []) if "data" in t), None)
                if t is None:
                    raise GstUnavailable("inference tensor missing from pipeline output")
                out.append(np.asarray(t["data"], np.float32).reshape(t["dims"]))
            traces.append({"pipeline": pipeline.replace(data, "<scratch>").replace(model_arg, "<model>"), "frames": len(chunk), "ms": round(ms, 1)})
    return np.concatenate(out, 0), {"engine": rt.label, "model": str(model_xml), "traces": traces}
