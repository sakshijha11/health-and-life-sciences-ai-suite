# Copyright © 2026 Intel Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Platform + application metrics, aligned with the HLS AI Suite metrics-collector contract.

Two sources for platform telemetry, same JSON shape as
``health-and-life-sciences-ai-suite/.../services/metrics-collector`` ``GET /metrics``::

    {"cpu_utilization": [[ts, pct]], "gpu_utilization": [[ts, pct]],
     "memory": [[ts, total_gb, used_gb, free_gb, pct]], "power": [[ts, pkg_w]],
     "npu_utilization": [[ts, pct]]}

* ``MICRO_METRICS_URL`` set  -> proxy the HLS ``intel/hl-ai-metrics-collector`` container
  (privileged; qmassa GPU, PCM power, sar CPU, NPU log) - identical numbers to the other HLS apps.
* unset (default)           -> built-in unprivileged sampler: psutil CPU/memory, i915/xe RC6
  idle residency for GPU busy, ``npu_busy_time_us`` for NPU busy, RAPL when readable.

Application metrics (pipeline latency percentiles, per-skill timings, LLM tokens/s, guardrail
hits) are derived from the audit stream via :data:`APP` (``AuditLog.write`` feeds it).
"""

from __future__ import annotations

import json
import logging
import os
import platform
import shutil
import statistics
import threading
import time
import urllib.request
from collections import Counter, defaultdict, deque
from datetime import datetime
from pathlib import Path
from typing import Any

import psutil

from .config import SETTINGS

log = logging.getLogger(__name__)

_DRM = Path("/sys/class/drm")
_ACCEL = Path("/sys/class/accel")
_RAPL = Path("/sys/class/powercap/intel-rapl:0")
_MAX_SAMPLES = 600


def _read_int(p: Path) -> int | None:
    try:
        return int(p.read_text().strip())
    except (OSError, ValueError):
        return None


def _gpu_idle_files() -> list[Path]:
    """RC6 / gt-idle residency counters (ms) for the render/compute GT of each Intel GPU."""
    out: list[Path] = []
    for card in sorted(_DRM.glob("card[0-9]*")):
        if "-" in card.name:
            continue
        for cand in (card / "gt" / "gt0" / "rc6_residency_ms",                       # i915
                     card / "device" / "tile0" / "gt0" / "gtidle" / "idle_residency_ms"):  # xe
            if _read_int(cand) is not None:
                out.append(cand)
                break
    return out


def _gpu_freq_file() -> Path | None:
    for card in sorted(_DRM.glob("card[0-9]*")):
        for cand in (card / "gt" / "gt0" / "rps_act_freq_mhz", card / "gt_act_freq_mhz",
                     card / "device" / "tile0" / "gt0" / "freq0" / "act_freq"):
            if _read_int(cand) is not None:
                return cand
    return None


def _npu_busy_file() -> Path | None:
    for dev in sorted(_ACCEL.glob("accel[0-9]*")):
        p = dev / "device" / "npu_busy_time_us"
        if _read_int(p) is not None:
            return p
    return None


class SystemCollector:
    """Background sampler producing HLS-shaped time series without elevated privileges."""

    def __init__(self, interval_s: float | None = None, maxlen: int = _MAX_SAMPLES):
        self.interval_s = max(0.25, interval_s or SETTINGS.metrics_interval_s)
        self.samples: deque[dict[str, Any]] = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._gpu_files = _gpu_idle_files()
        self._gpu_freq = _gpu_freq_file()
        self._npu = _npu_busy_file()
        rapl = _RAPL / "energy_uj"
        self._rapl = rapl if os.access(rapl, os.R_OK) else None
        self._rapl_max = _read_int(_RAPL / "max_energy_range_uj") or 2**63
        self._proc = psutil.Process()
        self._prev: dict[str, Any] = {}

    @property
    def capabilities(self) -> dict[str, bool]:
        return {"cpu": True, "memory": True, "gpu": bool(self._gpu_files),
                "npu": self._npu is not None, "power": self._rapl is not None}

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        psutil.cpu_percent(None)
        self._proc.cpu_percent(None)
        self._prev = self._counters()
        self._thread = threading.Thread(target=self._loop, name="metrics-sampler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def _counters(self) -> dict[str, Any]:
        return {"t": time.monotonic(),
                "gpu_idle": [_read_int(p) for p in self._gpu_files],
                "npu_busy": _read_int(self._npu) if self._npu else None,
                "energy": _read_int(self._rapl) if self._rapl else None}

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                self.sample()
            except Exception:  # noqa: BLE001 - never let telemetry kill the server
                log.exception("metrics sample failed")

    def sample(self) -> dict[str, Any]:
        cur, prev = self._counters(), self._prev
        dt = max(1e-3, cur["t"] - (prev.get("t") or cur["t"] - self.interval_s))
        vm = psutil.virtual_memory()
        s: dict[str, Any] = {
            "ts": datetime.now().isoformat(timespec="milliseconds"),
            "cpu": psutil.cpu_percent(None),
            "mem": [round(vm.total / 2**30, 2), round((vm.total - vm.available) / 2**30, 2),
                    round(vm.available / 2**30, 2), vm.percent],
            "app_cpu": round(self._proc.cpu_percent(None) / (psutil.cpu_count() or 1), 1),
            "app_rss_mb": round(self._proc.memory_info().rss / 2**20, 1),
        }
        busy = []
        for a, b in zip(prev.get("gpu_idle") or [], cur["gpu_idle"]):
            if a is not None and b is not None:
                busy.append(min(100.0, max(0.0, 100.0 * (1 - (b - a) / (dt * 1000)))))
        if busy:
            s["gpu"] = round(max(busy), 1)
        if self._gpu_freq:
            s["gpu_freq_mhz"] = _read_int(self._gpu_freq)
        a, b = prev.get("npu_busy"), cur["npu_busy"]
        if a is not None and b is not None:
            s["npu"] = round(min(100.0, max(0.0, 100.0 * (b - a) / (dt * 1e6))), 1)
        a, b = prev.get("energy"), cur["energy"]
        if a is not None and b is not None:
            s["power_w"] = round(((b - a) % self._rapl_max) / 1e6 / dt, 2)
        self._prev = cur
        with self._lock:
            self.samples.append(s)
        return s

    def payload(self, points: int = 120) -> dict[str, Any]:
        self.start()
        with self._lock:
            rows = list(self.samples)[-points:]
        out: dict[str, Any] = {
            "cpu_utilization": [[r["ts"], r["cpu"]] for r in rows],
            "gpu_utilization": [[r["ts"], r["gpu"]] for r in rows if "gpu" in r],
            "memory": [[r["ts"], *r["mem"]] for r in rows],
            "power": [[r["ts"], r["power_w"]] for r in rows if "power_w" in r],
            "npu_utilization": [[r["ts"], r["npu"]] for r in rows if "npu" in r],
            "gpu_frequency_mhz": [[r["ts"], r["gpu_freq_mhz"]] for r in rows if r.get("gpu_freq_mhz") is not None],
            "app_process": [[r["ts"], r["app_cpu"], r["app_rss_mb"]] for r in rows],
        }
        return out


def _no_proxy_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _remote_get(path: str, timeout: float = 2.0) -> Any:
    base = SETTINGS.metrics_url.rstrip("/")
    if not base.startswith(("http://", "https://")):
        raise ValueError("MICRO_METRICS_URL must be http(s)")
    with _no_proxy_opener().open(f"{base}{path}", timeout=timeout) as r:  # noqa: S310 - operator-configured URL
        return json.loads(r.read(4 * 2**20).decode("utf-8"))


_LOCAL = SystemCollector()


def system_metrics(points: int = 120) -> dict[str, Any]:
    """HLS-shaped metrics; proxied from the HLS collector when configured, else built-in."""
    points = max(1, min(points, _MAX_SAMPLES))
    local = _LOCAL.payload(points)
    if SETTINGS.metrics_url:
        try:
            remote = _remote_get("/metrics")
            out = {k: (v[-points:] if isinstance(v, list) else v) for k, v in remote.items()}
            out["app_process"] = local["app_process"]
            out["source"] = "hls-metrics-collector"
            return out
        except Exception as exc:  # noqa: BLE001
            local["remote_error"] = f"{type(exc).__name__}: {exc}"[:200]
    local["source"] = "builtin"
    local["capabilities"] = _LOCAL.capabilities
    return local


_PLATFORM: dict[str, Any] = {}


def _ov_devices() -> dict[str, str]:
    try:
        import openvino as ov

        core = ov.Core()
        return {d: str(core.get_property(d, "FULL_DEVICE_NAME")) for d in core.available_devices}
    except Exception:  # noqa: BLE001
        return {}


def platform_info() -> dict[str, Any]:
    """HLS ``/platform-info`` keys (Processor, NPU, iGPU, Memory, Storage) plus OS/OpenVINO."""
    local = _local_platform()
    if SETTINGS.metrics_url:
        try:
            return {**local, **_remote_get("/platform-info"), "source": "hls-metrics-collector"}
        except Exception:  # noqa: BLE001
            pass
    return local


def _local_platform() -> dict[str, Any]:
    if not _PLATFORM:
        cpu = platform.processor() or "Intel Processor"
        try:
            cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                       if line.lower().startswith("model name"))
        except (OSError, StopIteration):
            pass
        devs = _ov_devices()
        try:
            import openvino as ov

            ov_ver = ov.__version__.split("-")[0]
        except Exception:  # noqa: BLE001
            ov_ver = None
        _PLATFORM.update({
            "Processor": cpu,
            "NPU": devs.get("NPU"),
            "iGPU": devs.get("GPU") or devs.get("GPU.0"),
            "Memory": f"{round(psutil.virtual_memory().total / 2**30)} GB",
            "Storage": f"{shutil.disk_usage('/').total / 2**40:.2f} TB",
            "OS": f"{platform.system()} {platform.release()}",
            "OpenVINO": ov_ver,
            "Cores": f"{psutil.cpu_count(logical=False)}C / {psutil.cpu_count()}T",
            "source": "builtin",
        })
    return dict(_PLATFORM)


def _pct(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (k - lo), 3)


class AppMetrics:
    """Rolling application KPIs derived from audit records (thread-safe)."""

    def __init__(self, window: int = 50):
        self._lock = threading.Lock()
        self.window = window
        self.reset()

    def reset(self) -> None:
        self.started = time.time()
        self.pipelines: Counter[str] = Counter()
        self.durations: deque[float] = deque(maxlen=self.window)
        self.skills: dict[str, dict[str, float]] = defaultdict(lambda: {"count": 0, "total_s": 0.0, "failed": 0})
        self.last_run: dict[str, Any] = {"run_id": None, "steps": [], "status": None, "duration_s": None}
        self.llm = {"calls": 0, "errors": 0, "seconds": 0.0, "prompt_tokens": 0, "completion_tokens": 0}
        self.llm_latency: deque[float] = deque(maxlen=self.window)
        self.llm_agents: dict[str, dict[str, float]] = defaultdict(lambda: {"calls": 0, "seconds": 0.0, "completion_tokens": 0})
        self.guard = {"checked": 0, "blocked": 0, "redacted": 0}
        self.guard_layers: Counter[str] = Counter()
        self.plan_sources: Counter[str] = Counter()
        self.counters: Counter[str] = Counter()

    def observe(self, rec: dict[str, Any]) -> None:
        kind = rec.get("kind")
        with self._lock:
            if kind == "step":
                if rec.get("run_id") != self.last_run["run_id"]:
                    self.last_run = {"run_id": rec.get("run_id"), "steps": [], "status": "running", "duration_s": None}
                self.last_run["steps"].append({k: rec.get(k) for k in ("node", "skill", "status", "duration_s", "cpu_percent")})
                sk = self.skills[str(rec.get("skill"))]
                sk["count"] += 1
                sk["total_s"] += float(rec.get("duration_s") or 0)
                sk["failed"] += rec.get("status") not in ("ok", "fallback", "skipped")
            elif kind == "pipeline_end":
                status = str(rec.get("status") or "unknown")
                self.pipelines[status] += 1
                if rec.get("duration_s") is not None:
                    self.durations.append(float(rec["duration_s"]))
                self.last_run["status"], self.last_run["duration_s"] = status, rec.get("duration_s")
            elif kind == "llm_call":
                d = float(rec.get("duration_s") or 0)
                self.llm["calls"] += 1
                self.llm["errors"] += bool(rec.get("error"))
                self.llm["seconds"] += d
                self.llm["prompt_tokens"] += int(rec.get("prompt_tokens") or 0)
                self.llm["completion_tokens"] += int(rec.get("completion_tokens") or 0)
                self.llm_latency.append(d)
                ag = self.llm_agents[str(rec.get("agent"))]
                ag["calls"] += 1
                ag["seconds"] += d
                ag["completion_tokens"] += int(rec.get("completion_tokens") or 0)
            elif kind == "guardrail":
                self.guard["checked"] += 1
                self.guard["blocked"] += not rec.get("allowed", True)
                for f in rec.get("findings") or []:
                    self.guard_layers[str(f.get("layer"))] += 1
                    self.guard["redacted"] += f.get("action") == "redact"
            elif kind == "plan":
                self.plan_sources[str((rec.get("plan") or {}).get("source") or "unknown")] += 1
            elif kind in ("upload", "upload_rejected", "tool_blocked", "tool_call", "api_error", "llm_error", "run_error"):
                self.counters[kind] += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            d = list(self.durations)
            lat = list(self.llm_latency)
            llm = dict(self.llm)
            return {
                "uptime_s": round(time.time() - self.started, 1),
                "pipelines": {"total": sum(self.pipelines.values()), "by_status": dict(self.pipelines),
                              "p50_s": _pct(d, 0.5), "p90_s": _pct(d, 0.9), "p95_s": _pct(d, 0.95),
                              "mean_s": round(statistics.fmean(d), 3) if d else None, "window": len(d)},
                "last_run": {**self.last_run, "steps": list(self.last_run["steps"])},
                "skills": {k: {"count": int(v["count"]), "failed": int(v["failed"]),
                               "mean_s": round(v["total_s"] / v["count"], 3) if v["count"] else None}
                           for k, v in sorted(self.skills.items())},
                "llm": {**llm, "seconds": round(llm["seconds"], 2),
                        "p50_s": _pct(lat, 0.5), "p95_s": _pct(lat, 0.95),
                        "tokens_per_s": round(llm["completion_tokens"] / llm["seconds"], 1) if llm["seconds"] else None,
                        "by_agent": {k: {"calls": int(v["calls"]), "mean_s": round(v["seconds"] / v["calls"], 2),
                                         "tokens_per_s": round(v["completion_tokens"] / v["seconds"], 1) if v["seconds"] else None}
                                     for k, v in sorted(self.llm_agents.items()) if v["calls"]}},
                "guardrails": {**self.guard, "by_layer": dict(self.guard_layers)},
                "plan_sources": dict(self.plan_sources),
                "counters": dict(self.counters),
            }


APP = AppMetrics()


def start() -> None:
    _LOCAL.start()


def stop() -> None:
    _LOCAL.stop()
