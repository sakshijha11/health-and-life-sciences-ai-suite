<!--hide_directive
```{eval-rst}
.. meta::
   :description: Architecture and request flow of the Microscopy Agent sample application.
   :keywords: architecture, application flow, Google ADK, guardrails, human in the loop, OpenVINO
```
hide_directive-->

# Application Flow

## Architecture

![Microscopy Agent architecture](./images/hld.png)

| Layer | Component | Role |
| --- | --- | --- |
| Client | React UI | Upload, chat, channel and approval cards, results, audit, skills and metrics tabs |
| API | FastAPI | Upload checks, server-sent events for live progress, resume after a human answer |
| Agent runtime | Google ADK app | Workflow graph, LLM agents, plugins (guardrails, tool policy, audit and metrics, retry) |
| Deterministic core | Validator, intent check, rules planner, executor | Checks every plan; runs the steps; the request completes even if the LLM is down |
| Skills | 14 folders under `skills/` | `SKILL.md`, typed port contract and a Python script each |
| Models | OVMS and OpenVINO™ Runtime | Qwen3-8B (intent, plan, narrative), Qwen2.5-VL-7B (vision check), Qwen3Guard-Gen-0.6B (safety); image models in-process by default, or as DL Streamer pipelines when `MICRO_ENGINE=gstreamer` |
| Storage | `var/` | Uploads, runs, audit JSONL, sessions database, workflow memory |

## Two operating modes

| | Rules mode (`MICRO_LLM_BASE_URL` empty) | LLM mode (OVMS reachable) |
| --- | --- | --- |
| Intent | keyword rules | intent agent (Qwen3-8B), grounded by rules |
| Plan | goal skills and backward chaining | planner agent with read-only skill tools, up to 3 attempts with validator errors, then rules fallback |
| Guardrails | file checks, text rules, keyword scope check | plus Qwen3Guard and an LLM scope judge |
| Narrative | template | reporter agent; numbers only from the run summary |

## Two execution engines

The planner, validator, executor, guardrails, approval and audit are identical
for both engines. Only *how one model step runs* differs, and the typed result
that leaves the step is the same.

| | Default: OpenVINO Python | Opt-in: DL Streamer / GStreamer |
| --- | --- | --- |
| Selected by | nothing | `MICRO_ENGINE=gstreamer`, or `"backend": "gstreamer"` on one step |
| Detection (RF-DETR) | IR run in the skill, NumPy post-processing | `gvadetect` |
| Segmentation (micro-sam) | encoder and decoder IR | encoder as `gvainference`; decoder, masks and RLE stay in Python |
| Classification (ResNet) | IR on cropped boxes | `gvaattachroi` and `gvaclassify` |
| StarDist, classical steps, readers, calcium, report | in Python | unchanged (StarDist has no DL Streamer converter) |
| Device | CPU | CPU, or `MICRO_GST_DEVICE=GPU` for detection and classification |
| Visible in the app | - | engine badge on the step, generated pipeline on hover (`engine_trace`), `GET /api/health` `engine` |
| If unavailable | - | the step falls back to the default engine and the run log says so |

```bash
# default
PYTHONPATH=src python -m microscopy_agent.server --port 8090
# DL Streamer (needs the DL Streamer image locally, or a native install)
MICRO_ENGINE=gstreamer PYTHONPATH=src python -m microscopy_agent.server --port 8090
```

Both engines pass the same end-to-end cases (53 of 53). See the README section
"Two execution engines" for the environment variables and the HLD, section 6.2,
for the findings and limits.

## Request flow

![Microscopy Agent request flow](./images/lld.png)

1. **Upload.** The server checks the file name, extension, magic bytes, size,
   archive safety and pixel budget, then reads only the header (shape, type,
   channel names, pixel size).
2. **Message.** The guardrail plugin normalises the text, blocks prompt
   injection and code, redacts PHI-like patterns, and runs the safety model and
   the scope check. Out-of-scope requests (for example diagnosis questions) are
   refused and audited.
3. **Understand.** The intent agent turns the sentence into a task, targets and
   options.
4. **Plan.** The agent first looks for a saved workflow or a remembered plan
   for the same kind of request. Otherwise the planner agent builds a pipeline.
   The validator checks skills, port types, cycles, formats, limits and
   parameters, and an intent check confirms the plan delivers what was asked.
5. **Human in the loop.** For images with more than three channels the agent
   asks which 1-3 channels the models should use and suggests a mapping. It then
   shows the plan as a graph and waits for **Run** or **Cancel**. The workflow
   state is saved, so it resumes exactly where it paused.
6. **Execute.** The executor runs the steps level by level, with retries and
   backend fallbacks, and streams the time and CPU use of each step.
7. **Finish.** The reporter writes a short explanation, followed by the exact
   measured values copied from the result files, and the download links.

## Skills

| Skill | Inputs -> outputs | Default backend |
| --- | --- | --- |
| ome-zarr-reader | ImageRef -> ImageStack | zarr, multiscale level selection |
| ome-tiff-reader | ImageRef -> ImageStack | tifffile, OME-XML channels and pixel size |
| standard-image-reader | ImageRef -> ImageStack | PNG and JPEG |
| dicom-reader | ImageRef -> ImageStack | DICOM VL whole-slide microscopy; PHI tags are never exported |
| opencv-preprocess | ImageStack -> TileSet | channel mapping, percentile normalisation, tiling; raw 16-bit kept |
| cell-detection | TileSet -> Detections | classical Otsu and watershed; RF-DETR IR selectable |
| cell-segmentation | TileSet + Detections -> Instances | classical per-box Otsu |
| stardist-segmentation | TileSet -> Instances | StarDist 2D versatile fluo as OpenVINO IR |
| cell-classification | TileSet + Instances -> ClassifiedInstances | marker and morphology rules |
| morphology-measure | TileSet + Instances -> MeasurementTable | area, perimeter, circularity, solidity, eccentricity, per-channel intensity |
| results-report | objects (+ table) -> Report | overlay, CSV, JSON, COCO, Geti dataset zip |
| calcium-traces | ImageRef -> Report | ROIs, dF/F, transients, rate, synchrony |
| geti-hci-dag | ImageRef -> Report | whole high-content imaging pipeline as one skill |
| image-inspect | ImageStack -> InspectionReport | metadata and statistics; optional VLM description |

`models.yaml` is the single swap point for models. Drop in an OpenVINO IR (for
example a model exported from Intel® Geti™), set its `path` and restart; skills
with `backend: auto` use it. Every result names the backend that produced it.

## Guardrails

| Layer | Checks | On failure |
| --- | --- | --- |
| Files | safe name, extension allow-list, magic bytes, size, zip-slip and zip-bomb, pixel budget, confined paths | upload rejected and audited |
| Text | control characters, length, prompt injection, shell, SQL and path patterns, PHI redaction | refusal or redaction |
| Safety | Qwen3Guard-Gen-0.6B when served | refusal |
| Scope | LLM judge plus deterministic rules | refusal with a hint on what the app can do |
| Image | VLM check that the image is a microscopy image, when served | warning in the result |
| Tools | LLM agents can only read skill descriptions; execution only through the validated plan | blocked and audited |

## Memory

- Every successful plan is stored under an intent signature and recalled before
  the LLM is called, so repeated requests skip planning. Type `replan` to force
  a fresh plan.
- Named workflows: `save this workflow as <name>` and `run workflow <name>`,
  or the `/api/workflows` REST endpoints.

## Metrics

The `/api/metrics` and `/api/platform-info` endpoints use the same format as
the HLS AI Suite metrics collector. Set `MICRO_METRICS_URL` to use the
collector; otherwise a built-in sampler reports CPU, memory, iGPU and NPU use.
`/api/metrics/app` reports pipeline latency, per-step time, LLM calls and
guardrail counts, derived from the audit log.
