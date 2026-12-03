"""Xeon / Core Ultra benchmark of the full agent pipeline (ITEP-96814).

    PYTHONPATH=src python benchmark/run_benchmark.py --repeat 3
    MICRO_LLM_BASE_URL=http://127.0.0.1:8000/v3 PYTHONPATH=src python benchmark/run_benchmark.py --repeat 1

Writes benchmark/results/bench_<mode>_<host>_<ts>.csv (one row per stage/step per
repetition) and a matching *_system.json. Repetition 0 is a warm-up and is tagged
`warmup=1` (model compile, OS cache) so it can be excluded from the medians.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import platform
import socket
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
os.environ.setdefault("MICRO_VAR_DIR", tempfile.mkdtemp(prefix="micro-bench-"))
sys.path.insert(0, str(ROOT / "src"))

import psutil  # noqa: E402

from microscopy_agent import llm  # noqa: E402
from microscopy_agent.app import APP_NAME, build_runner  # noqa: E402
from microscopy_agent.cli import converse, image_state  # noqa: E402

POC = ROOT.parent / "microscopy_poc"
SYN = Path(tempfile.mkdtemp(prefix="micro-bench-img-"))  # synthetic images: the benchmark runs on any machine
SCENARIOS = [
    {"name": "jpg_count", "image": POC / "sample.jpg", "text": "count the cells"},
    {"name": "jpg_measure", "image": POC / "sample.jpg", "text": "segment the cells and measure their area"},
    {"name": "tonsil_full", "image": POC / "sbiad800" / "Tonsil 1.ome.zarr", "text": "replan: classify and measure the cells",
     "channels": [0, 1, 2]},
    {"name": "syn_count", "image": SYN / "nuclei.png", "text": "count the cells"},
    {"name": "syn_stardist", "image": SYN / "nuclei.png", "text": "count the nuclei using stardist"},
    {"name": "syn_multiplex", "image": SYN / "multiplex.ome.tif", "text": "classify and measure the cells",
     "channels": [0, 1, 2]},
    {"name": "syn_calcium_video", "image": SYN / "calcium.mp4", "text": "analyse the calcium activity"},
]
FIELDS = ["scenario", "mode", "rep", "warmup", "stage", "skill", "executed_skill", "status", "duration_s",
          "cpu_percent", "objects", "wall_s", "peak_rss_mb"]


class RssSampler(threading.Thread):
    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.proc, self.peak, self.stop = psutil.Process(), 0, threading.Event()

    def run(self) -> None:
        while not self.stop.is_set():
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(0.05)


def system_info() -> dict[str, Any]:
    import openvino as ov

    core = ov.Core()
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.processor())
    flags = next((set(line.split(":", 1)[1].split()) for line in Path("/proc/cpuinfo").read_text().splitlines()
                  if line.startswith("flags")), set())
    return {
        "host": socket.gethostname(), "cpu": cpu, "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "isa": sorted(f for f in flags if f in ("avx2", "avx512f", "avx512_bf16", "avx512_vnni", "avx_vnni",
                                                "amx_bf16", "amx_int8", "amx_tile")),
        "omp_threads": os.environ.get("OMP_NUM_THREADS"),
        "os": platform.platform(), "python": platform.python_version(), "openvino": ov.__version__,
        "ov_devices": {d: core.get_property(d, "FULL_DEVICE_NAME") for d in core.available_devices},
        "llm_mode": "llm" if llm.enabled() else "rules",
        "llm_models": sorted(llm._health["models"]) if llm.enabled() else [],  # noqa: SLF001
    }


async def one(runner: Any, sc: dict[str, Any], state: dict[str, Any]) -> tuple[list[dict[str, Any]], float, dict]:
    s = await runner.session_service.create_session(app_name=APP_NAME, user_id="bench", state={"image": state})
    marks: list[tuple[str, float, dict]] = []
    t0 = time.perf_counter()
    answers = {"approval": {"approved": True}, "channel_mapping": {"channel_mapping": {
        "strategy": "rgb", "channels": sc.get("channels", [0, 1, 2])}}}
    res = await converse(runner, "bench", s.id, sc["text"], answers, lambda ev: marks.append((ev["type"], time.perf_counter(), ev)))
    wall = time.perf_counter() - t0
    rows, prev = [], t0
    for kind, t, ev in marks:
        if kind == "step":
            rows.append({"stage": f"step:{ev['node_id']}", "skill": ev.get("skill"), "executed_skill": ev.get("executed_skill"),
                         "status": ev.get("status"), "duration_s": ev.get("duration_s"), "cpu_percent": ev.get("cpu_percent")})
        elif kind in ("intent", "plan", "narrative"):
            src = ev.get("note") if kind == "intent" else ev.get("source") or (ev.get("plan") or {}).get("source")
            rows.append({"stage": kind, "status": src, "duration_s": round(t - prev, 3)})
        prev = t
    return rows, wall, res


def _objects(res: dict[str, Any]) -> Any:
    run = next((e for e in res["events"] if e["type"] == "run"), {})
    for d in (run.get("deliverables") or {}).values():
        if isinstance(d, dict) and "count" in d:
            return d["count"]
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=3, help="repetitions per scenario (first is warm-up)")
    ap.add_argument("--only", help="comma-separated scenario names")
    ap.add_argument("--synthetic", action="store_true", help="only the syn_* scenarios (no sample data needed)")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT / "eval"))
    import synth

    for name in ("nuclei.png", "multiplex.ome.tif", "calcium.mp4"):
        synth.BUILDERS[name](SYN / name)
    info = system_info()
    mode = info["llm_mode"]
    print(json.dumps(info, indent=1))
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = HERE / "results" / f"bench_{mode}_{info['host']}_{stamp}.csv"
    out.parent.mkdir(exist_ok=True)
    out.with_name(out.stem + "_system.json").write_text(json.dumps(info, indent=1))

    runner = build_runner(persistent=False)
    walls: dict[str, list[float]] = {}
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for sc in SCENARIOS:
            if a.only and sc["name"] not in a.only.split(","):
                continue
            if a.synthetic and not sc["name"].startswith("syn_"):
                continue
            if not sc["image"].exists():
                print(f"skip {sc['name']}: {sc['image']} missing")
                continue
            state = image_state(sc["image"])
            for rep in range(a.repeat):
                sampler = RssSampler()
                sampler.start()
                rows, wall, res = asyncio.run(one(runner, sc, state))
                sampler.stop.set()
                sampler.join()
                status = (res.get("final") or {}).get("status")
                common = {"scenario": sc["name"], "mode": mode, "rep": rep, "warmup": int(rep == 0 and a.repeat > 1)}
                for r in rows:
                    w.writerow({**common, **r})
                w.writerow({**common, "stage": "total", "status": status, "objects": _objects(res), "wall_s": round(wall, 3),
                            "peak_rss_mb": round(sampler.peak / 2**20, 1)})
                fh.flush()
                if not common["warmup"]:
                    walls.setdefault(sc["name"], []).append(wall)
                print(f"{sc['name']:<12} rep {rep} {status:<9} {wall:7.2f}s  objects={_objects(res)}  "
                      f"rss={sampler.peak / 2**20:.0f}MB")
    print("\nmedian wall (excluding warm-up):")
    for k, v in walls.items():
        print(f"  {k:<12} {statistics.median(v):7.2f}s  (n={len(v)})")
    print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
