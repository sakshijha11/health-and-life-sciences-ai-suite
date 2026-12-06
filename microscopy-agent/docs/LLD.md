# Microscopy Planner Agent - Low-Level Design

Companion to [HLD.md](HLD.md). Code: `src/microscopy_agent/` (Python 3.12, google-adk 2.x,
LiteLLM -> OVMS), `skills/`, `ui/` (React 18 + Vite 6 + TypeScript).

## 1. Module map

| Module | Responsibility |
|---|---|
| `config.py` | Frozen `Settings` from `MICRO_*` env vars (read at import time) |
| `app.py` | Builds the ADK `App` (workflow + 4 plugins) and `Runner` (`SqliteSessionService`) |
| `workflow.py` | ADK `Workflow` graph: `orchestrate`, `understand`, `make_plan`, `ask_user`, `start_run`, `step`, `finish_run`, `narrate`; intent grounding and `intent_errors` |
| `agents.py` | `intent_agent`, `planner_agent` (with `SkillToolset`), `reporter_agent`; template narrative |
| `planner.py` | `rule_intent` (keywords + negation; `_SEG_BACKEND` / `_CLS_BACKEND` for "SAM", "resnet", "blood smear", "white blood cells"), `compose` (goal skills + backward chaining), `hci_dag_plan`, `parse_plan`, `planner_request` |
| `validator.py` | `validate` (types, DAG, formats, limits, params schema), `repair` (insert readers/producers, rewire), `describe` (UI graph) |
| `executor.py` | `RunState`, `new_run`, `levels` (topological layers), `execute_step` (retry, fallback, timings, CPU %, `StepRecord.engine_trace`) |
| `gst_engine.py` | Opt-in DL Streamer / GStreamer engine: `requested`, `status`, `runtime`, `tag_model`, `detect`, `classify`, `embed`; raises `GstUnavailable` (section 3.4) |
| `registry.py` | Loads `skills/*/SKILL.md` + `references/contract.json`; ADK `Skill` objects; catalogue |
| `ports.py` | Typed port payloads and the compatibility (subtype) rules |
| `plan.py` | Pydantic `IntentSpec`, `PlanNode`, `PipelinePlan` |
| `guardrails.py` | L0-L3 checks, `GuardDecision`/`Finding`, `quote_untrusted` |
| `plugins.py` | `AuditLog` (JSONL), `InputGuardrailPlugin`, `ToolPolicyPlugin`, `AuditMetricsPlugin` |
| `memory.py` | `WorkflowMemory`: intent-signature templates + named saved workflows as ADK skill folders (`SKILL.md` + `references/plan.json`, atomic writes, legacy JSON migration) |
| `llm.py` | OVMS health/served models, ADK `LiteLlm` model, `chat_json`, `guard_check`, `describe_image` |
| `models.py` | `models.yaml` registry, OpenVINO compile cache, Geti IR `rt_info/model_info` metadata (labels, mean, scale; read with `.astype(str)` because OpenVINO 2026 returns `OVAny`) |
| `probe.py`, `imaging.py` | Header-only image probe at upload; shared image utilities |
| `server.py` | FastAPI: sessions, upload (L0), chat/resume over SSE, artifacts, audit, workflows, metrics, static UI |
| `metrics.py` | `SystemCollector` (built-in sampler), HLS metrics-collector proxy, `platform_info`, `AppMetrics` (KPIs from audit records) |
| `cli.py` | Terminal front end with the same runner (HITL answered via `--channels` / `--approve`) |
| `tools/` (outside `src/`) | `convert_microsam.py` (micro-sam -> encoder + decoder IR), `train_resnet_bloodmnist.py` (ResNet-18 -> IR with `model_info`), `convert_stardist.py` |

## 2. Data contracts

### 2.1 Intent

```python
class IntentSpec(BaseModel):
    task: Literal["count","detect","segment","classify","measure","full_analysis","inspect","calcium","out_of_scope"]
    wants_measurements: bool = False
    monolithic: bool = False          # explicit "standard Geti HCI pipeline"
    skip_measurements: bool = False   # explicit negation ("skip shape measurements")
    channel_mapping: dict | None      # {"strategy":"rgb"|"grayscale"|"auto","channels":[...]}
    detection_backend: Literal["auto","geti","rfdetr","classical","stardist"] | None
    segmentation_backend: Literal["microsam"] | None       # from the text only (rules)
    classification_backend: Literal["resnet"] | None       # from the text only (rules)
    describe_image: bool = False
    confidence: float; reason: str; source: Literal["llm","rules"]
```

How the LLM intent is grounded against the user's text (`understand`):

* Facts the user did not state are dropped: the channel mapping unless channels or channel names appear in the text, and the backend unless a backend word appears. An LLM `stardist` is kept only if the text says StarDist ("segment with SAM" must not become StarDist).
* The open-model backends (`segmentation_backend`, `classification_backend`) always come from the rules, never from the LLM.
* Explicit rule facts win:
  * the channel mapping parsed from the text;
  * `monolithic` (the one-step DAG is used only when named);
  * `skip_measurements`.
* The task is never downgraded below a capability the user named (rank: inspect < count/detect < segment < classify/measure < full_analysis). An explicit negation turns `full_analysis` into `classify`.

### 2.2 Plan

```json
{"plan_id":"a1b2c3d4e5f6","name":"count","source":"llm|rules|memory|manual|template",
 "nodes":[{"id":"read","skill":"ome-tiff-reader","params":{},"inputs":{"image":"$input"}},
          {"id":"prep","skill":"opencv-preprocess","params":{"channel_mapping":{"strategy":"rgb","channels":[0,1,3]}},
           "inputs":{"stack":"read.stack"}},
          {"id":"detect","skill":"cell-detection","inputs":{"tiles":"prep.tiles"}},
          {"id":"report","skill":"results-report","inputs":{"tiles":"prep.tiles","objects":"detect.detections"}}],
 "outputs":["report.report"]}
```

### 2.3 Port types

```mermaid
flowchart LR
  ImageRef --> ImageStack --> TileSet --> Detections --> Instances --> ClassifiedInstances
  Instances --> MeasurementTable
  TileSet & Detections & MeasurementTable --> Report
  ImageStack --> InspectionReport
  ImageRef -->|geti-hci-dag| Report
```

Subtypes: a `Detections` input accepts `Instances` and `ClassifiedInstances`; an
`Instances` input accepts `ClassifiedInstances`. `TileSet` carries the 8-bit RGB view
*and* the raw native-dtype stack plus the channel mapping, so measurements and
classification features use raw 16-bit intensities (ITEP-96793).

### 2.4 Skill contract (`skills/<name>/references/contract.json`)

```json
{"entrypoint":"scripts/detect.py:run","category":"detection","status":"available|planned",
 "tickets":["ITEP-96794"],"cost":2,
 "inputs":{"tiles":{"types":["TileSet"],"required":true}},
 "outputs":{"detections":"Detections"},
 "params":{"type":"object","additionalProperties":false,"properties":{"backend":{"enum":["auto","geti","rfdetr","classical","gstreamer"]}}},
 "fallbacks":[]}
```

`SKILL.md` holds the ADK Skills frontmatter (`name`, `description`, `metadata.tickets`)
and the human or LLM documentation. Entry point signature:
`run(inputs: dict, params: dict, ctx: SkillContext) -> dict[port, payload]`. A
`SkillError` is recoverable (retry or fallback); any other exception fails the step.

**Adding a skill** = new folder + `SKILL.md` + `contract.json` + script. The registry,
planner prompt, validator, UI skills tab and catalogue pick it up on restart, with no
other code changes.

## 3. Workflow internals (ADK)

| Node | `rerun_on_resume` | Side effects | Notes |
|---|---|---|---|
| `orchestrate` | True | none (only `ctx.run_node`) | Regex fast paths: save / run saved / replan |
| `understand` | True | audit `intent` | `intent_agent` via `ctx.run_node`; LLM errors fall back to rules |
| `make_plan` | True | audit `plan` | memory -> LLM (max 3, errors fed back) -> rules; `finalise` = drop defaults (and, for LLM plans, reader `level`/`series` and any `backend` the user did not name), repair, apply params, validate, intent check |
| `ask_user` | False | none | yields `RequestInput(interrupt_id, message, payload)` |
| `start_run` | default | creates run dir, audit `pipeline_start` | |
| `step` | default | runs skill in a thread, audit `step` | one per node; nodes of a level run with `asyncio.gather` on sub-branches |
| `finish_run` | default | memory `remember`, audit `pipeline_end` | collects deliverable files; drops the run from `RUNS` to free arrays and masks |
| `narrate` | True | audit `llm_error` on failure | appends the research-use disclaimer |

On resume, ADK replays `orchestrate`. Child nodes that already completed return their
recorded output, so uploads, runs and audit records are not duplicated (covered by
`tests/test_workflow.py`).

### 3.1 Planner loop

```mermaid
flowchart TB
  A[intent] --> M{memory hit<br/>and valid?}
  M -- yes --> OK
  M -- no --> L{LLM up?}
  L -- yes --> P[planner_agent<br/>attempt i] --> F[finalise: repair + validate + intent_errors]
  F -- errors and i<3 --> P
  F -- ok --> OK[plan]
  F -- errors and i=3 --> R
  L -- no --> R[compose rules] --> F2[finalise] --> OK
```

The planner prompt contains the compact skill catalogue (name, ports, params, cost). The
agent may call `load_skill` / `load_skill_resource` (read-only) for details. On the second
and third attempts it receives the validator and intent errors verbatim, e.g.
`task 'classify' needs a step producing ClassifiedInstances: add one of ['cell-classification']`.

### 3.2 Executor

* `levels(plan)` gives Kahn layers; independent nodes in a layer run in parallel.
* `execute_step`, for each candidate in [planned skill, same skill with `backend:auto`, each `fallbacks` skill]:
  * up to 2 attempts on `SkillError`;
  * the outputs of a fallback skill are mapped back onto the original port names by type;
  * the status is `ok`, `fallback`, `failed` or `skipped` (an upstream step failed);
  * every attempt adds a note.
* Each step records `duration_s`, `cpu_percent` (process CPU time / wall time), the executed skill and `engine_trace` (the pipelines a DL Streamer step ran; empty for in-process steps). The SSE `step` event and the UI carry it.
* Artifacts live in memory in `RunState.artifacts["node.port"]`, which is held in a bounded `RunStore` (16 runs) only while the run executes. Files go to `var/runs/<run_id>/<node>/`.

### 3.3 Open-model adapters

The intent backends reach the skills as params: `_apply_params` sets `cell-segmentation.backend`
and `cell-classification.backend`, and `hci_dag_plan` passes `segmentation_backend` /
`classification_backend` into the composite DAG. The memory signature includes `s=` / `c=`, so
a SAM plan is never recalled for a plain request.

| Adapter | Model files | Pre-processing | Post-processing |
|---|---|---|---|
| `segment.py` `microsam` (`kind: sam_box`) | `microsam_vitb_lm_encoder.xml` [1,3,1024,1024] 0-255 + `*_decoder.xml` (embeddings + boxes[N,4]) | longest side resized to 1024 and padded; large images in 1024 px windows with 128 px overlap, each box assigned to the window containing it | masks [N,1,256,256] -> upsampled, threshold 0, largest component, crop-local COCO RLE; `mask_score` = predicted IoU; decoder batch 64 |
| `classify.py` `resnet` (`kind: resnet_cls`) | `resnet18_bloodmnist_64.xml`, labels / mean / scale in `model_info` | square context crop of `crop_scale` (1.5) x the longest box side, resized to 64 px | softmax; top probability < `min_score` (0.5) -> `unknown`; `top3` kept per cell |

A Geti IR uses the `kind: geti` path of the same skills, with labels and normalisation taken
from its own `model_info`.

### 3.4 DL Streamer engine (`gst_engine.py`, opt-in)

Selected with `MICRO_ENGINE=gstreamer` or `backend: "gstreamer"` on a node of `cell-detection`,
`cell-segmentation` or `cell-classification`. The default path is unchanged. The skill calls
`gst_engine.detect / classify / embed`, then runs its own post-processing on the parsed result.

| Function | Pipeline (paths masked as `<scratch>` / `<model>` in the trace) | Returns |
|---|---|---|
| `detect(tiles, model_xml, model_type, threshold)` | `multifilesrc ! pngdec ! videoconvert ! gvadetect model=<model> ! gvametaconvert ! gvametapublish ! fakesink` | boxes, scores, labels per tile |
| `classify(rgb, boxes, model_xml, crop_scale)` | `filesrc ! pngdec ! videoconvert ! gvaattachroi ! gvaclassify model=<model> ! gvametaconvert add-tensor-data=true ...` | per-box logits (softmax and the `unknown` cut-off stay in the skill) |
| `embed(images, model_xml)` | `multifilesrc ! pngdec ! videoconvert ! gvainference model=<model> ! gvametaconvert add-tensor-data=true ...` (batches of 4 windows) | SAM image embeddings (decoder stays in-process) |

* `tag_model(xml, model_type, input_shape)` copies the IR into `var/gst_models` and writes
  `model_info`: converter, labels, normalisation and `color_space=RGB` (without it DL Streamer
  feeds BGR). The SAM encoder copy is reshaped to a static 1x3x1024x1024.
* `runtime()` prefers a native `gst-launch-1.0` with the DL Streamer plugins; otherwise it uses
  the local image (`MICRO_DLSTREAMER_IMAGE`, never pulled automatically) in one persistent
  container (`micro-gst-<hash>`, `docker exec`, no network, only `var/gst_runs` rw and
  `var/gst_models` ro mounted). Missing runtime, image or plugin raises `GstUnavailable`,
  which the skill turns into `SkillUnavailable`; the executor then runs the in-process path.
* Frames go through PNG files (`appsrc` was unreliable); `ie-config=CACHE_DIR` is not supported,
  so every launch loads the model (~1.1 s).
* The meta returned to the executor is `{engine, model, traces:[{pipeline, frames, regions?, ms}]}`;
  the skill adds it with `ctx.log`, and `execute_step` stores it as `StepRecord.engine_trace`.
* Not covered: StarDist (33 channels per pixel, no DL Streamer converter) stays in-process.
* Known difference: DL Streamer resizes without anti-aliasing, so classifier scores can differ
  slightly (153 of 154 labels identical) and a score near 0.5 can flip to or from `unknown`.

## 4. Guardrail implementation

```mermaid
flowchart LR
  T[text] --> N[NFKC + strip control/bidi] --> LEN{len <= 2000}
  LEN -- no --> X[refuse]
  LEN --> INJ{injection / code<br/>patterns} -- hit --> X
  INJ --> PHI[PHI redaction] --> L2{guard model served?}
  L2 -- yes --> G[Qwen3Guard] -- unsafe --> X
  L2 -- no --> W[warn in audit]
  G & W --> L3[scope judge<br/>LLM JSON + rules]
  L3 -- out of scope / low conf --> X
  L3 -- in scope --> AG[agents]
```

* Hard rule categories (`weapons_bio`, `clinical_diagnosis`, `radiology`) override an LLM "in scope" verdict.
* An in-scope verdict below `MICRO_DOMAIN_MIN_CONF` (0.6) is refused unless the rules also say in scope.
* App commands (save/run/list workflow) skip the LLM judge.
* The plugin is skipped on HITL resumes (a FunctionResponse has no text). The resume payload is validated instead: `check_mapping` (indices in range, 1-3 channels) and an exact interrupt id, with HTTP 409 otherwise.
* Refusals are returned as a normal final event and written to the audit log with every `Finding`.

## 5. API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | version, mode (`rules`/`llm`), served models, skill count, `engine` (active execution engine and DL Streamer availability) |
| GET | `/api/skills` / `/api/models` | catalogue (incl. planned) / model registry status |
| POST/GET/PATCH | `/api/sessions[/{sid}]` | create, read (image, pending HITL), toggle approval / result review (PATCH sends only the changed flag) |
| POST | `/api/sessions/{sid}/upload` | multipart, L0 guardrails, probe -> image info |
| POST | `/api/sessions/{sid}/messages` | SSE stream for one user turn |
| POST | `/api/sessions/{sid}/resume` | SSE stream after answering `input_request` |
| GET | `/api/sessions/{sid}/runs/{run}/files/{rel}` | artifacts (png/csv/json/zip only, run must belong to the session, path-confined) |
| GET | `/api/sessions/{sid}/audit` | session audit trail |
| GET/POST/DELETE | `/api/workflows[/{name}]` | saved workflows (POST validates + repairs the plan) |
| GET | `/api/metrics?points=N` | HLS `/metrics` shape (+ `gpu_frequency_mhz`, `app_process`, `source`, `capabilities`) |
| GET | `/api/platform-info` | HLS `/platform-info` keys + OS, OpenVINO, cores |
| GET | `/api/metrics/app` | pipeline p50/p90/p95, last run steps, per-skill and per-agent LLM stats, guardrail counts |

SSE events: `intent`, `plan`, `run_started`, `step`, `run`, `narrative`,
`input_request`, `message`, `final`, `error`, `done`.

Server hardening:
* Binds to 127.0.0.1 and serves the UI from the same origin with a strict CSP, nosniff, DENY framing and no-referrer.
* CORS allow-list.
* Per-session lock (a busy session gets an error, not a queue) and a global semaphore of 2 concurrent runs.
* Streamed upload with a byte limit and SHA-256.
* Internal errors are never echoed to the client; they go to the audit log.

## 6. Audit record schema

One JSONL file per session in `var/audit/<session>.jsonl`. Every record has
`{ts, session, kind, ...}`.

| kind | payload |
|---|---|
| `upload` / `upload_rejected` | name, format, size_bytes, sha256, info / filename (quoted), reason |
| `guardrail` | invocation, input_sha256, input_chars, allowed, category, message, findings[layer, rule, action, detail] (raw text is never logged) |
| `hitl_response` | invocation (resume of an interrupt) |
| `run_start` / `run_end` / `run_error` | invocation, duration_s / error |
| `intent` | intent, note (llm / rules mode / fallback reason) |
| `plan` | plan, attempts[source, attempt, errors] |
| `tool_call` / `tool_blocked` / `tool_result` | tool, args (truncated) / reason / result_chars |
| `llm_call` / `llm_error` | agent, model, duration_s, prompt_tokens, completion_tokens / error |
| `pipeline_start` / `step` / `pipeline_end` | run_id, plan_id / node, skill, status, duration_s, cpu_percent, notes, error / status, duration_s |
| `api_error` | type and truncated message |

## 7. Configuration

| Env var | Default | Meaning |
|---|---|---|
| `MICRO_LLM_BASE_URL` | empty (rules mode) | OVMS OpenAI endpoint, e.g. `http://127.0.0.1:8000/v3` |
| `MICRO_PLANNER_MODEL` / `MICRO_VLM_MODEL` / `MICRO_GUARD_MODEL` | Qwen3-8B / Qwen2.5-VL-7B / Qwen3Guard-Gen-0.6B | served model names |
| `MICRO_LLM_DISABLE_THINKING` | 1 | sends `enable_thinking=false` (Qwen3) |
| `MICRO_PLANNER_MAX_ATTEMPTS` | 3 | LLM re-plan attempts |
| `MICRO_MAX_PROMPT_CHARS` / `MICRO_MAX_UPLOAD_MB` / `MICRO_MAX_PIXELS` / `MICRO_MAX_PLAN_NODES` / `MICRO_MAX_TILES` | 2000 / 2048 / 16384² / 20 / 400 | limits |
| `MICRO_DOMAIN_MIN_CONF` | 0.6 | L3 confidence threshold |
| `MICRO_VAR_DIR`, `MICRO_SKILLS_DIR` | `var/`, `skills/` | storage, skill root |
| `MICRO_MODEL_<SECTION>_<NAME>` | - | override a `models.yaml` IR path |
| `MICRO_ENGINE` | `inprocess` | `gstreamer` runs detection, SAM encoder and classification as DL Streamer pipelines (per node: `backend: "gstreamer"`) |
| `MICRO_DLSTREAMER_IMAGE` | `intel/dlstreamer-pipeline-server:2026.3.0-ubuntu24-rc2` | local image used when no native DL Streamer exists (never pulled automatically) |
| `MICRO_GST_PERSIST` | 1 | keep one container alive between launches (0 = one `docker run` per call) |
| `MICRO_GST_TIMEOUT_S` | 300 | per-launch timeout |
| `MICRO_GST_DEVICE` | model entry device (CPU) | device for DL Streamer detection / classification (`GPU`: 40 tiles 2.1 s vs 6.2 s on CPU; FP16, boxes can shift slightly). SAM encoder stays on CPU |
| `MICRO_METRICS_URL` | empty (built-in sampler) | HLS metrics-collector base URL, e.g. `http://127.0.0.1:9000`; proxied without the HTTP proxy, 2 s timeout, built-in fallback |
| `MICRO_METRICS_INTERVAL_S` | 1.0 | built-in sample interval (ring buffer of 600 samples) |

### 7.1 Metrics internals

* `SystemCollector` is a daemon thread started in the FastAPI lifespan (lazily on first request otherwise).
  Each sample holds:
  * CPU % (psutil) and memory `[total, used, free, %]` in GB;
  * iGPU busy = `1 - d(rc6_residency_ms) / dt` on i915 `gt0` (xe: `gtidle/idle_residency_ms`), the max over cards;
  * `rps_act_freq_mhz`;
  * NPU busy = `d(npu_busy_time_us) / dt`;
  * package W from RAPL `energy_uj` (wrap-safe) only if readable;
  * agent process CPU % (normalised to all cores) and RSS.
* Remote mode returns the collector payload truncated to `points`, adds `app_process` and `source`, and
  on any error falls back to the built-in sample with `remote_error`. `platform_info` merges the remote
  fields over the local ones (OpenVINO `FULL_DEVICE_NAME`s, cached).
* `AppMetrics.observe(rec)` is called from `AuditLog.write` under a lock. Windows are the last 50
  pipelines and LLM calls; the last run is keyed by `run_id`. Step `cpu_percent` is process CPU time over
  wall time (100 = one core), so the UI shows it as "cores".
* `server.main()` filters `/api/metrics*` polls from the uvicorn access log.

## 8. UI

`ui/src` (layout and theme follow the HLS AI Suite UI; `assets/BrandSlot.svg` is copied from it):
* `api.ts`: fetch client; parses the SSE body of a POST via `TextDecoderStream`.
* `App.tsx`: shell (header, top panel with New session / approval switch / mode badge / Guide, left panel, tabs chat/audit/skills/metrics, collapsible right panel, footer), session, upload and an event reducer.
* `Metrics.tsx`: `useMetrics` poller (2 s, paused when hidden), `ConfigurationAccordion`, `PerformanceAccordion`, `ResourceAccordion` (Chart.js lines in the HLS colours).
* `Accordion.tsx`, `Guide.tsx`: HLS-style accordion and the workflow guide modal.
* `Dag.tsx`: layered DAG coloured by step status; a badge on steps that ran on DL Streamer, with the generated pipeline in the tooltip (`engine_trace`).
* `Prompts.tsx`: channel mapping, approval and result-review (accept / re-plan with feedback) prompts.
* `Results.tsx`: KPIs, overlay, CSV preview, downloads.
* `Audit.tsx`: the audit trail.

Built with `npm run build` into `ui/dist`, which FastAPI serves. In dev, `npm run dev`
proxies `/api` to port 8090.

## 9. Testing

* `tests/`: pytest, 185 tests, about 20 s, rules mode, no network. Model correctness tests: micro-sam masks synthetic discs (area within 15 %), ResNet on 160 BloodMNIST test cells (accuracy > 0.9); both skip when the IRs are absent. `tests/test_gstreamer.py` covers the engine flag, tagging, trace and fallback, and skips the live pipelines when the runtime or the model IR is not available. Covers guardrails, the planner/validator, the workflow (HITL, no duplicate side effects), the API (SSE, HITL resume, artifact access control), metrics (HLS shape, app KPIs, collector proxy + fallback against a fake collector), DICOM, StarDist, calcium and the Geti dataset export.
* `eval/run_e2e.py`: 53 ground-truth cases on synthetic images (count, F1, area error, phenotype/state accuracy, calcium ROI/event F1, metadata); rules 53/53 with the default engine and 53/53 with `MICRO_ENGINE=gstreamer` (case `SM1` exercises the SAM encoder); LLM 47/47 on the earlier 47-case set.
* The plan check `intent_errors` rejects plans that skip a requested capability and plans that use StarDist when the user did not ask for it.
* `eval/run_eval.py`: 30 planner cases and 50 guardrail cases, in rules or LLM mode.
* `benchmark/run_benchmark.py`: latency, CPU and memory per scenario.
* `tools/ui_screenshots.py`: Playwright end-to-end UI flow.
