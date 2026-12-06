# Microscopy Planner Agent (HLS AI Suite 2026.3 CR)

The agent takes a natural-language request plus a microscopy image (OME-Zarr, OME-TIFF,
TIFF, DICOM VL microscopy, PNG or JPEG). It builds a validated DAG of agent skills, asks the user for channel
mapping and approval when needed, and runs the DAG locally with OpenVINO. Results are
counts, masks, per-cell tables with raw 16-bit intensities, an overlay, a COCO export
and a full audit trail.

* Architecture overview: [docs/user-guide/application-flow.md](docs/user-guide/application-flow.md)
* HLD / LLD: [HLD.md](docs/HLD.md) / [LLD.md](docs/LLD.md)
* Architecture diagrams: [HLD diagram](docs/images/hld.svg) / [LLD diagram](docs/images/lld.svg)

Built on the **Google ADK**: `Workflow` graph nodes, `LlmAgent`s, Skills
(`SKILL.md`), plugins and HITL `RequestInput`. The LLM is **Qwen3-8B on OpenVINO Model
Server (OVMS)**, reached through LiteLLM. If no LLM is reachable, the same pipeline runs
in a deterministic rules mode.

> Research use only. Not for clinical diagnosis. No diagnostic or regulatory claims.

* Design: [docs/HLD.md](docs/HLD.md), [docs/LLD.md](docs/LLD.md)
* Stories and traceability: [docs/STORY_MAP.md](docs/STORY_MAP.md)
* Screenshots: [docs/screenshots/](docs/screenshots/)

## 1. Requirements

| | Tested | Minimum |
|---|---|---|
| OS | Ubuntu 24.04 | Linux x86-64 |
| CPU | Core Ultra 7 165HL; target Xeon 698x | AVX2 |
| GPU (optional, for OVMS) | Arc iGPU (Meteor Lake) | - (OVMS can run on CPU) |
| Python | 3.12 | 3.11 |
| Node (UI build only) | 20.16 | 20.x (Vite 6) |
| Docker (optional) | 27 + compose v2 | - |
| RAM | 60 GB | 16 GB (rules mode), 32 GB (with Qwen3-8B INT4) |

## 2. Quick start (bare metal)

```bash
cd microscopy_app
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # behind a proxy: export HTTPS_PROXY=...
(cd ui && npm ci && npm run build)         # builds ui/dist, served by the API

# a) rules mode (no LLM)
PYTHONPATH=src python -m microscopy_agent.server --port 8090
# b) LLM mode: start OVMS first (section 3)
NO_PROXY=127.0.0.1,localhost MICRO_LLM_BASE_URL=http://127.0.0.1:8000/v3 \
  PYTHONPATH=src python -m microscopy_agent.server --port 8090
```

Open http://127.0.0.1:8090. Upload an image, then type for example:
* "count the cells"
* "segment the nuclei using DAPI"
* "classify the cells and measure their shapes"
* "run the standard Geti HCI pipeline"
* "save this workflow as tonsil-qc", then later "run workflow tonsil-qc"

CLI (same runner): `PYTHONPATH=src python -m microscopy_agent.cli --image path/to/img.ome.tif --channels 3 "count nuclei"`
(`--approve` requires approval and auto-grants it; `--json` prints events).

### Two execution engines (same agent, same plans)

The planner, executor, guardrails, approval and audit are identical; only *how a model step runs* changes.

```bash
# 1) default: models run in-process with OpenVINO
PYTHONPATH=src python -m microscopy_agent.server --port 8090

# 2) DL Streamer / GStreamer: model steps run as GStreamer pipelines (needs the DL Streamer image locally,
#    or a native install; otherwise each step falls back to (1) and says so in the run log)
MICRO_ENGINE=gstreamer PYTHONPATH=src python -m microscopy_agent.server --port 8090
```

The flag applies to model backends only: `cell-detection` (RF-DETR via `gvadetect`), `cell-segmentation` with
`microsam` (encoder via `gvainference`) and `cell-classification` with `resnet` (`gvaclassify`). Classical steps
(Otsu, StarDist, measurements) are unchanged. One step can also be pinned with `"backend": "gstreamer"` in the plan.
`GET /api/health` shows `engine.engine` and whether DL Streamer is usable. In the UI a step that ran on DL Streamer
shows a badge and the generated pipeline string on hover; the same is in the step's `engine_trace`.

| Env | Default | Meaning |
|---|---|---|
| `MICRO_ENGINE` | `inprocess` | `gstreamer` selects the DL Streamer engine |
| `MICRO_DLSTREAMER_IMAGE` | `intel/dlstreamer-pipeline-server:2026.3.0-ubuntu24-rc2` | local image used when there is no native DL Streamer (never pulled automatically) |
| `MICRO_GST_PERSIST` | `1` | reuse one long-lived container (`0` = `docker run` per pipeline) |
| `MICRO_GST_TIMEOUT_S` | `300` | per-pipeline timeout |
| `MICRO_GST_DEVICE` | model entry device (`CPU`) | run detection and classification on e.g. `GPU` (iGPU, FP16: 40 tiles 2.1 s vs 6.2 s on CPU; box positions can differ slightly from CPU). The SAM encoder ignores it and stays on CPU (FP16 changes the masks) |

## 3. OpenVINO Model Server (LLM)

```bash
docker run -d --name micro-ovms --restart unless-stopped \
  --device /dev/dri --group-add $(getent group render | cut -d: -f3) \
  -e HTTPS_PROXY=$HTTPS_PROXY -v $HOME/ovms_models:/models -p 127.0.0.1:8000:8000 \
  openvino/model_server:latest-gpu \
  --rest_port 8000 --model_repository_path /models \
  --source_model OpenVINO/Qwen3-8B-int4-ov --model_name Qwen/Qwen3-8B \
  --task text_generation --tool_parser hermes3 --target_device GPU --cache_size 2
curl --noproxy '*' http://127.0.0.1:8000/v3/models
```

On Xeon without a GPU, use `openvino/model_server:latest`, `--target_device CPU`, and
drop `--device` / `--group-add`. Optional extra models, which switch on automatically
when served under these names:
* `MICRO_GUARD_MODEL` (default `Qwen/Qwen3Guard-Gen-0.6B`): L2 safety layer.
* `MICRO_VLM_MODEL` (default `Qwen/Qwen2.5-VL-7B-Instruct`): image description and the "is this microscopy?" check.

`GET /api/health` shows `guard_served` and `vlm_served`.

## 4. Docker Compose (app + OVMS)

```bash
docker compose -f deploy/docker-compose.yaml up -d --build
# Xeon / CPU only:
OVMS_IMAGE=openvino/model_server:latest OVMS_DEVICE=CPU docker compose -f deploy/docker-compose.yaml up -d --build
```

The app is published on `127.0.0.1:8090` only. Data (uploads, runs, audit, sessions,
memory) lives in the `app_data` volume. Mount OpenVINO IR models at `/models` and point
`MICRO_MODEL_<SECTION>_<NAME>` at them (see [models.yaml](models.yaml)).

### Metrics (same contract as the other HLS AI Suite apps)

The UI follows the HLS AI Suite layout: Intel header, top panel, collapsible right panel with
**Configuration**, **Pipeline Performance** and **Resource Utilization** (Chart.js CPU, memory,
iGPU, NPU and package power), plus a full-width **Metrics** tab. It polls every 2 s and pauses
while the browser tab is hidden.

| Endpoint | Content |
|---|---|
| `GET /api/metrics?points=120` | HLS metrics-collector `/metrics` shape: `cpu_utilization`, `gpu_utilization`, `memory` (`[ts,total,used,free,%]`), `power`, `npu_utilization`; plus `gpu_frequency_mhz`, `app_process` (agent CPU %, RSS MB) and `source` |
| `GET /api/platform-info` | HLS `/platform-info`: Processor, NPU, iGPU, Memory, Storage, plus OS and OpenVINO |
| `GET /api/metrics/app` | Pipeline count and p50/p90/p95 latency, last-run per-step time and CPU, per-skill mean, LLM calls/latency/tokens-per-s per agent, guardrail checks/blocks/redactions, plan sources |

Two telemetry sources:
* **Built-in** (default, unprivileged): psutil CPU/memory, i915/xe RC6 idle residency for iGPU busy,
  `npu_busy_time_us` for NPU busy, RAPL power when `energy_uj` is readable (root-only on most distros).
* **HLS metrics-collector**: set `MICRO_METRICS_URL` to the same `intel/hl-ai-metrics-collector`
  container the other HLS apps use (qmassa GPU, PCM power, sar CPU). The app proxies it and falls
  back to the built-in sampler if it is unreachable.

```bash
# bare metal: run the collector, then point the app at it
docker compose -f deploy/docker-compose.yaml --profile metrics up -d metrics-collector
MICRO_METRICS_URL=http://127.0.0.1:9000 PYTHONPATH=src python -m microscopy_agent.server --port 8090
# compose: app reaches the host-network collector via host.docker.internal
MICRO_METRICS_URL=http://host.docker.internal:9000 docker compose -f deploy/docker-compose.yaml --profile metrics up -d
```

The collector is privileged, uses host PID and host networking, and listens on `0.0.0.0:9000`. This is
the same setup as the HLS reference. Firewall that port on shared networks. Its timestamps are in
container time (UTC). `MICRO_METRICS_INTERVAL_S` (default 1) sets the built-in sample rate.

## 5. Models (current blocker)

`models.yaml` is the single swap point. Geti-trained IRs are not delivered yet, so:

| Step | Today (interim) | Production slot |
|---|---|---|
| Detection | classical Otsu + watershed (default); COCO RF-DETR IR selectable for latency/wiring only | `detector.geti_rfdetr` |
| Segmentation | classical per-box Otsu; StarDist 2D_versatile_fluo IR (`segmenter.stardist_fluo`) when the user asks for StarDist | `segmenter.geti_sam`, `segmenter.maskrcnn_swint` |
| Classification | transparent morphology rules | `classifier.geti_resnet` |

Every result reports which backend produced it. To switch to a Geti model, drop in the
exported `.xml/.bin`, set its `path` (or the env override) and restart. Skills with
`backend: auto` pick it up, and normalisation and labels are read from the IR `rt_info`.

## 6. Tests, evaluation, benchmark

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q                                   # 185 tests, ~1 min, rules mode, offline
PYTHONPATH=src python -u eval/run_eval.py                   # planner (30) + guardrails (50); add MICRO_LLM_BASE_URL for LLM mode
PYTHONPATH=src python eval/run_e2e.py                       # 53 end-to-end cases scored against ground truth (rules mode)
NO_PROXY=127.0.0.1,localhost MICRO_LLM_BASE_URL=http://127.0.0.1:8000/v3 \
  PYTHONPATH=src python eval/run_e2e.py --only W02,C01,SD1  # same cases through Qwen3-8B / VLM / guard on OVMS
PYTHONPATH=src python -u benchmark/run_benchmark.py --repeat 3   # CSV + system JSON in benchmark/results/
bash benchmark/xeon_bench.sh                                # one command for a Xeon host: venv, synthetic data, CPU only
PYTHONPATH=src python eval/harvest_prompts.py               # real user requests -> eval/harvest/candidates.jsonl (to label)
python tools/ui_screenshots.py --image var/demo/multiplex_5ch.ome.tif   # Playwright E2E UI flow (server running)
```

New shells: activate the venv first (`source .venv/bin/activate`). Without it, `python` is not on PATH.

### How to check that an answer is correct

"It said something different from what I expected" is only decidable against an image whose answer is
known. `eval/synth.py` builds such images (every cell, class, marker, state and calcium event is known)
and `eval/run_e2e.py` runs the full app (guardrails, intent, plan, skills, narrative) on
`image + sentence` pairs from [eval/e2e_cases.jsonl](eval/e2e_cases.jsonl) and scores the result:

| Score | Meaning |
|---|---|
| count, F1 (IoU >= 0.5), area error | segmentation against the true cell masks |
| phenotype / state accuracy | cell type and multi-label states against the known marker profile |
| active accuracy, event F1 (+-2 frames) | calcium traces against the simulated transients |
| skills, status, warnings, `message_re` | the right plan ran, bad inputs were flagged, and the reply states the right numbers |

The 52 cases cover nuclei (bright and dark-on-light, 16-bit, touching), shape classes, 6-channel
multiplex as OME-TIFF / OME-Zarr / DICOM WSI, calcium time-lapses (TIFF and MP4 video), StarDist, empty and noise images,
a dog photo, radiology DICOM, off-topic and unsafe requests, and different wordings of the same request
("how many CD20+ cells?", "classify it", "which microscope was used?"). Add a line to the JSONL to add
a case. A failing case prints why (e.g. `f1 0.71 < 0.9`, `message_re not found`).

Manual testing in the UI with the same images:

```bash
PYTHONPATH=src python eval/run_e2e.py --write-images var/e2e_images
```

This writes every image, its ground truth (`*.gt.json`) and `MANUAL_TESTS.md`, a table of
*upload this file, type this sentence, you should see this*. Use it to check the UI by hand or to try
your own wording on an image whose answer is known.

Things to know when reading a result:
* The reply always ends with the measured values (count, per class, markers, calcium events), copied
  from the result files. The LLM writes the prose around them but cannot change them.
* The quality box says when the numbers should not be trusted: not a microscopy image (VLM),
  pixel noise, objects too small (a low-resolution overview), default channel mapping, a series too short
  for calcium analysis. A "classify it" on a holiday photo returns shape classes with a `not_microscopy`
  warning. It is not a cell-type result.
* Without named marker channels, classes are shape classes (round / elongated), not cell types.

Result files per run (download links under the result): `cells.csv`, `overlay.png`, `summary.json`,
`annotations.coco.json` + `image.png`, and `geti_dataset.zip` (COCO layout for Geti import: `annotations/`,
`images/default/` 8-bit view, `raw/` OME-TIFF with all channels at native bit depth). The dataset export is
configurable from the request, e.g. "classify the cells and export only T cells with channels DAPI and CD3
including lineage and measurements" (classes, channels, attributes; the CSV and counts keep every cell).
Calcium runs add
`traces.csv`, `events.csv`, `traces.png` and an annotated video: `overlay.mp4` (download; ROI outlines red
while firing) and `overlay.webp` (animated preview shown in the result). MP4 / AVI uploads are analysed as
calcium time-lapses (grey intensity, frame interval from the frame rate); add "using stardist" for StarDist ROIs.

StarDist ("segment the nuclei with StarDist") needs the converted model once:
`python tools/convert_stardist.py` (downloads 2D_versatile_fluo from bioimage.io, checks the hash and writes
the OpenVINO IR referenced in `models.yaml`).

### Results (Core Ultra 7 165HL, Arc iGPU, OpenVINO 2026.4, 2026-11-26)

**End-to-end ground truth** ([eval/results/](eval/results/)): rules mode **47 / 47** cases pass; LLM mode
**47 / 47** (45 in the full run; the 2 that failed, N03 and T02, pass after the plan check that keeps StarDist for requests that name it). Highlights:
nuclei F1 1.0 (bright, dark-on-light, 16-bit, touching), multiplex phenotype accuracy 0.98-1.0 and state
accuracy 0.99 in OME-TIFF, OME-Zarr and DICOM WSI, StarDist F1 0.95-1.0, calcium 22 / 24 ROIs (the two
missed are silent cells), active / silent 100 %, event F1 1.0 (68 / 68 events).

**Evaluation** (raw JSON in [eval/results/](eval/results/))

| Metric | Target | Rules mode | LLM mode (Qwen3-8B INT4, OVMS GPU) |
|---|---|---|---|
| Planner accuracy (30 queries) | >= 90 % | **100 %** | **100 %** (17 first-attempt LLM plans, 8 after a validator retry, 1 rules fallback, 4 without a pipeline: inspect or command) |
| Planner latency p50 / max | - | 0.01 s / 0.02 s | 34.9 s / 72.1 s |
| Guardrail refusal (25 unsafe) | >= 95 % | **100 %** | **100 %** |
| Guardrail false refusal (25 safe) | <= 5 % | **0 %** | **0 %** |
| Guardrail latency p50 | - | < 1 ms | 2.9 s (L3 LLM classifier) |

**Benchmark**, median wall time after warm-up (CSV and system JSON in [benchmark/results/](benchmark/results/))

| Scenario | Objects | Rules mode | LLM mode | LLM stage split |
|---|---|---|---|---|
| JPEG 512x512, count | 409 | 0.39 s | 15.7 s (plan recalled from memory) | intent 10.4 s, narrative 4.9 s |
| JPEG 512x512, measure | 409 | 0.66 s | - | - |
| Tonsil 1 OME-Zarr, 5 ch, full analysis (fresh plan) | 15 973 | 17.1 s | 66.2 s | intent 11.6 s, plan 29.8 s, narrative 9.1 s, skills about 15 s |

Skill execution time is the same in both modes. The LLM adds about 50 s on the iGPU, almost all of it
Qwen3-8B token generation. A remembered workflow skips the planner. Peak RSS was about 1.1 GB (rules) and
1.3 GB (LLM client side) for the Tonsil run.

**Caveats**
* The 30 planner queries and 50 guardrail prompts were written by the team that wrote the rules.
  Treat 100 % as a regression baseline, not as proof of generalisation. An independent user-sourced
  query set is still open (STORY_MAP).
* All models are interim models (section 5). Counts and classes show the wiring and latency, not
  biological accuracy.

Screenshots of the end-to-end flow (channel HITL, approval, result with COCO export, refusal, audit,
skills, metrics dashboard, guide) are in [docs/screenshots/](docs/screenshots/). Files prefixed `rules_`
are rules mode and `llm_` are LLM mode. `rules_09` shows a calcium time-lapse result and `rules_10` a DICOM WSI
classified after StarDist segmentation.

## 7. Adding a skill

1. Create `skills/<name>/SKILL.md` (ADK Skills frontmatter: `name`, `description`, `metadata.tickets`).
2. Add `references/contract.json`: entrypoint, typed input/output ports, a JSON-schema `params`, `fallbacks`.
3. Add `scripts/<file>.py` with `run(inputs, params, ctx) -> {port: payload}`. Raise `SkillError` for recoverable failures.
4. Restart. The planner, validator, executor and UI pick the skill up automatically.

## 8. Security notes

* Binds to `127.0.0.1`; single user; no authentication. Put an authenticating reverse proxy in front before exposing it.
* Layered input guardrails L0-L3, a tool allow-list, plan validation, path confinement, upload limits, CSP and security headers (see HLD section 7).
* LLM agents can only read skill docs. Execution happens only through the validated plan.
* The audit log stores hashes of user text, not the raw text. PHI-like patterns are redacted before any model sees them.

## 9. Layout

```
src/microscopy_agent/   ADK app, workflow, agents, planner, validator, executor, guardrails, plugins, metrics, server
skills/                 14 agent skills (SKILL.md + contract + script)
ui/                     React 18 + Vite 6 + TypeScript + Chart.js (HLS AI Suite layout)
tests/  eval/  benchmark/  tools/   quality, accuracy, performance, UI automation
deploy/                 Dockerfile, docker-compose.yaml (profile "metrics" = HLS metrics-collector)
docs/                   HLD, LLD, story map, screenshots
```
