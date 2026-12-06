# Microscopy Planner Agent - High-Level Design

HLS AI Suite 2026.3 CR (Greenstone). Sample application: an AI agent that turns a
biologist's natural-language request plus an OME-Zarr / OME-TIFF / TIFF / PNG / JPEG
image into a validated, typed DAG of agent skills, runs it locally on Intel hardware and
returns counts, masks, per-cell tables and an overlay with a full audit trail.

> Research use only. The suite makes no diagnostic or regulatory claims.

## 1. Scope and goals

| Goal | How it is met |
|---|---|
| Auto workflow from NL intent (ITEP-96805, 96810) | ADK `Workflow` graph: guardrails -> intent agent -> planner agent -> validator/repair -> executor |
| Extensible skills (96796-96804, 96809) | One folder per skill with `SKILL.md` (ADK Skills format) + typed ports; the planner discovers skills at start-up |
| Manual workflows (96806) | Save / run / delete named workflows, stored as ADK skill folders (`SKILL.md` + `references/plan.json`), or post a plan to `/api/workflows` |
| Input guardrails (96807) | Layers L0 (files) to L4 (image), deterministic first, LLM second, fail-closed |
| Local execution (96808) | OpenVINO IR models in-process by default, or as DL Streamer / GStreamer pipelines when `MICRO_ENGINE=gstreamer` (section 6.2); LLM served by OVMS on the same host; no cloud calls |
| Composition (96811) | Typed ports `ImageRef -> ImageStack -> TileSet -> Detections -> Instances -> ...` |
| Retry / fallback (96812) | Per-step retry, backend fallback (`auto`), skill fallbacks (e.g. StarDist -> cell-segmentation), LLM re-plan with validator errors; "are the results acceptable?" review after the run re-plans with the user's feedback |
| Web UI (96813) | FastAPI + SSE, React UI with DAG view, HITL prompts, results, audit, skills |
| Benchmark (96814) | Per-stage latency, CPU %, peak RSS, LLM latency; CSV + system JSON |
| Audit (96815) | JSONL per session: guardrail decisions, intent, plan attempts, each step, model calls, uploads |

Non-goals: clinical use, multi-tenant auth (bind to 127.0.0.1; put an authenticating
proxy in front for network use), training models (Geti owns training: 96788-96793). The
open ResNet-18 BloodMNIST classifier (section 6.1) was trained only as a stand-in to exercise
the pipeline until the Geti models are delivered.

## 2. Context

```mermaid
flowchart LR
  user([Biologist]) -->|browser| ui[React UI]
  ui -->|REST + SSE| api[FastAPI server]
  api --> adk[ADK Runner<br/>App + Plugins + Workflow]
  adk -->|OpenAI-compatible /v3| ovms[(OVMS<br/>Qwen3-8B on Arc GPU)]
  adk --> skills[Skill registry<br/>skills/*/SKILL.md]
  skills --> ov[OpenVINO Runtime<br/>models.yaml: Geti IR slots +<br/>open stand-ins micro-sam, ResNet-18,<br/>StarDist, RF-DETR]
  adk --> store[(var/: uploads, runs,<br/>audit JSONL, sessions.db,<br/>workflow memory)]
  skills -.->|opt-in: MICRO_ENGINE=gstreamer| gst[DL Streamer engine<br/>gst_engine.py: same IR as<br/>gvadetect / gvainference / gvaclassify]
  gst -.->|unavailable: in-process| ov
  geti[[Intel Geti]] -.exports IR + metadata.-> ov
```

Deployment target: Xeon 698x / Ubuntu 24.04 (P2 "Enabled on Xeon CPU"). Developed and
measured on Core Ultra 7 165HL (CPU + Arc iGPU). Everything runs on one host.

## 3. Two operating modes

| | Rules mode (`MICRO_LLM_BASE_URL` empty) | LLM mode (OVMS reachable) |
|---|---|---|
| Intent | keyword rules (`rule_intent`) | `intent_agent` (Qwen3-8B), grounded by rules |
| Plan | goal skills + backward chaining (`compose`) | `planner_agent` with ADK `SkillToolset` (read-only), up to 3 attempts fed with validator errors, then rules fallback |
| L2/L3 guardrails | L1 + keyword domain judge | + Qwen3Guard-Gen-0.6B (if served) + LLM scope judge (JSON) |
| Narrative | deterministic template | `reporter_agent`, numbers only from the run summary |

The same Workflow, validator, executor and audit run in both modes. If the LLM is down,
every request still completes in rules mode instead of failing.

## 4. Logical architecture

```mermaid
flowchart TB
  subgraph Plugins["ADK Plugins (cross-cutting)"]
    G[InputGuardrailPlugin<br/>L1-L3 on every user message]
    T[ToolPolicyPlugin<br/>skill allow-list, read-only tools]
    A[AuditMetricsPlugin<br/>JSONL + timings + token usage]
    R[ReflectAndRetryToolPlugin]
  end
  subgraph WF["ADK Workflow: microscopy_workflow"]
    O[orchestrate] --> U[understand<br/>intent_agent + rules grounding]
    O --> P[make_plan<br/>memory -> planner_agent -> rules]
    O --> H1{{ask_user: channel mapping<br/>RequestInput}}
    O --> H2{{ask_user: approval<br/>RequestInput}}
    O --> S[start_run] --> X[step x N<br/>parallel per DAG level]
    X --> F[finish_run] --> N[narrate<br/>reporter_agent / template]
  end
  P --> V[validator: types, cycles,<br/>formats, limits + repair]
  X --> E[executor: retry, fallback,<br/>artifacts, CPU%, timings]
  E --> SK[skills/*/scripts]
  P <--> M[(workflow memory<br/>templates + saved)]
```

## 5. Request lifecycle

```mermaid
sequenceDiagram
  participant UI
  participant API as FastAPI
  participant GP as Guardrail plugin
  participant WF as Workflow
  participant LLM as OVMS
  participant EX as Executor
  UI->>API: POST /upload (file)
  API->>API: L0 name/ext/magic, size, zip-slip/bomb, pixel budget, probe
  UI->>API: POST /messages "count nuclei using DAPI"
  API->>GP: on_user_message
  GP->>GP: L1 normalise, injection/code, PHI redaction
  GP->>LLM: L2 safety, L3 scope judge (LLM mode)
  alt blocked
    GP-->>UI: SSE final (refusal) + audit
  else allowed
    GP->>WF: sanitised text
    WF->>LLM: intent_agent
    WF->>LLM: planner_agent (load_skill)
    WF->>WF: validate + repair + intent check (re-plan on errors)
    WF-->>UI: SSE intent, plan (DAG)
    opt >3 channels and no mapping given
      WF-->>UI: input_request channel_mapping
      UI->>API: POST /resume
    end
    opt approval on
      WF-->>UI: input_request approval
      UI->>API: POST /resume {approved:true}
    end
    WF->>EX: run DAG level by level
    EX-->>UI: SSE step events
    WF->>LLM: reporter_agent
    WF-->>UI: SSE run, narrative, final
  end
```

## 6. Skills (agent skill catalogue)

| Skill | Ticket | Inputs -> outputs | Backend today | Swap-in |
|---|---|---|---|---|
| ome-zarr-reader | 96803 / 96788 | ImageRef -> ImageStack | zarr, multiscale level select | - |
| ome-tiff-reader | 96804 / 96789 | ImageRef -> ImageStack | tifffile, OME-XML channels, pixel size | - |
| standard-image-reader | - | ImageRef -> ImageStack | PNG/JPEG | - |
| opencv-preprocess | 96802 / 96793 | ImageStack -> TileSet | channel mapping (HITL), percentile normalise, grid split; raw 16-bit kept | - |
| cell-detection | 96794 | TileSet -> Detections | classical Otsu + watershed; RF-DETR COCO IR (wiring/latency only) | Geti RF-DETR IR |
| cell-segmentation | 96796 / 96797 | TileSet + Detections -> Instances | classical per-box Otsu (`auto` default); micro-sam vit_b_lm box-prompted SAM as OpenVINO encoder + decoder IR (`microsam`, when the user names SAM) | Geti SAM (`geti_sam`), MaskRCNN-SwinT (`maskrcnn_swint`) |
| stardist-segmentation | 96800 (P4) | TileSet -> Instances | StarDist 2D_versatile_fluo as OpenVINO IR, tiled, star-convex polygon NMS in NumPy; used when the user names StarDist (replaces detect + segment) | - |
| cell-classification | 96798 / 96793 | TileSet + Instances -> ClassifiedInstances | marker phenotypes from named channels, transparent morphology rules + raw-intensity features; ResNet-18 BloodMNIST IR, 8 blood-cell classes (`resnet`, when the user names ResNet / blood or white cells) | Geti ResNet IR (`geti_resnet`) |
| morphology-measure | 96801 | TileSet + Instances -> MeasurementTable | area, perimeter, circularity, solidity, eccentricity, per-channel raw intensity | ImageJ MorphoLibJ parity |
| results-report | 96794 / 96791 / 96792 / 96793 | TileSet + objects (+table) -> Report | overlay PNG, CSV, JSON, hierarchical COCO, `geti_dataset.zip` (COCO layout + native-depth OME-TIFF); configurable export classes / channels / attributes from an "export ..." clause | - |
| dicom-reader | 96790 | ImageRef -> ImageStack | pydicom VL WSI: tiled frames, optical paths as channels, instrument metadata, PHI tags never exported | - |
| calcium-traces | 96795 | ImageRef -> Report | T-axis TIFF / OME-TIFF: ROIs, dF/F, transients, rate, synchrony, traces plot | - |
| geti-hci-dag | 96799 / 96794 | ImageRef -> Report | whole HCI DAG as one skill (the "DCI agent"); detection, segmentation and classification backends selectable | Geti models |
| image-inspect | 96808 | ImageStack -> InspectionReport | metadata/statistics; optional VLM description | Qwen2.5-VL on OVMS |

### 6.1 Model layer: Geti slots and open stand-ins

The Geti-trained models are not delivered yet. `models.yaml` is the single swap point: every
model the skills can use is an entry with an OpenVINO IR path. `backend: auto` picks the first
*available* entry marked for auto selection, so setting the path of a `geti_*` entry switches
the pipeline to it (or set `MICRO_MODEL_<SECTION>_<NAME>`). Labels,
mean and scale are read from the IR's `rt_info/model_info`, which Geti writes on export.

Adapter readiness per slot (the agent, planner, contracts and UI never change; only the model I/O
code inside the one skill):

| Slot | Status when its path is set |
|---|---|
| `geti_rfdetr` | runs through the DETR adapter (raw boxes + logits outputs, as the RF-DETR COCO IR) |
| `geti_sam` | runs through the micro-sam adapter if exported as encoder + box-prompt decoder (`kind: sam_box`); otherwise the adapter is added with the export |
| `maskrcnn_swint` | adapter added with the export |
| `geti_resnet` | adapter added with the export (template: the `resnet` crop + `model_info` path) |

```mermaid
flowchart LR
  subgraph Y["models.yaml"]
    D1["detector.geti_rfdetr<br/>path: null"]
    D2["detector.rfdetr_coco<br/>auto: false"]
    S1["segmenter.geti_sam<br/>path: null"]
    S2["segmenter.maskrcnn_swint<br/>path: null"]
    S3["segmenter.microsam_vitb_lm<br/>auto: false"]
    C1["classifier.geti_resnet<br/>path: null"]
    C2["classifier.resnet18_bloodmnist<br/>auto: false"]
  end
  U["user text<br/>'with SAM', 'resnet'"] --> I[intent backend] --> SK[skill backend param]
  SK -- named --> S3 & C2
  SK -- auto --> D1 & S1 & C1
  D1 & S1 & C1 -. not available .-> CL[classical / Otsu /<br/>markers + morphology]
```

| Step (ticket) | Geti slot (pending) | Open stand-in in use | Measured (CPU, 16 threads) |
|---|---|---|---|
| Detection (96794) | `geti_rfdetr` | classical Otsu-watershed; RF-DETR COCO (wiring only) | classical detector fragments blood smears (41 objects for 8 white cells): the main gap |
| SAM (96797) | `geti_sam` | micro-sam vit_b_lm (bioimage.io, CC-BY-4.0), `tools/convert_microsam.py` | mask IoU vs PyTorch 0.97 / 0.94; about 6 s per 1024 px window (150 boxes) |
| MaskRCNN-SwinT (96796) | `maskrcnn_swint` | none (skipped for now) | - |
| ResNet (96798) | `geti_resnet` | ResNet-18 on MedMNIST BloodMNIST (CC BY 4.0), `tools/train_resnet_bloodmnist.py` | test 98.0 %; 90 % on boxes from our own pipeline; about 0.2 s per 150 cells |

The open stand-ins are never selected by `auto` (they are domain-specific); the user selects
them by naming them. Every result names the model that ran (`model` field, narrative).

### 6.2 Execution engines: in-process (default) and DL Streamer (opt-in)

The engine is a property of one skill call, not of the agent. Planner, validator, guardrails,
HITL, executor, memory and audit are identical for both engines; only how the model is run
inside `cell-detection`, `cell-segmentation` (SAM encoder) and `cell-classification` differs.

| | In-process (default) | DL Streamer (opt-in) |
|---|---|---|
| Selected by | nothing | `MICRO_ENGINE=gstreamer`, or `backend: gstreamer` on one node |
| Model run as | OpenVINO `compile_model` in the skill | `gst-launch-1.0` pipeline in `gst_engine.py` |
| Detection | RF-DETR IR + NumPy post-processing | `gvadetect` (converter read from the IR) |
| Segmentation | micro-sam encoder + decoder IR | encoder via `gvainference` (static-shape copy); decoder, masks and RLE unchanged |
| Classification | ResNet IR on cropped boxes | `gvaattachroi` + `gvaclassify`; softmax and `unknown` cut-off unchanged |
| Runtime | host Python | native DL Streamer if installed, else the local `intel/dlstreamer-pipeline-server` image in one persistent, network-less container |
| Not supported | - | StarDist (33 values per pixel, no converter): stays in-process |

```mermaid
flowchart LR
  S[skill call] --> Q{engine?}
  Q -- default --> P[in-process OpenVINO]
  Q -- gstreamer --> G[gst_engine: tag IR, write tiles,<br/>gst-launch, parse JSON]
  G -- GstUnavailable --> P
  G --> R[same typed result + engine_trace]
  P --> R
```

Findings that shaped the integration (all measured, local only):

* DL Streamer takes the converter, labels, scaling and **channel order** from the IR's
  `rt_info/model_info`. Without `color_space=RGB` it feeds BGR and the output is silently wrong,
  so `gst_engine.tag_model()` writes it on a copy of the IR (the source IR is not modified).
* DL Streamer needs a static input shape; the micro-sam encoder IR is dynamic, so a pinned copy
  (1x3x1024x1024) is used.
* DL Streamer resizes without anti-aliasing. Classifier probabilities stay close (153 of 154
  labels identical on the test set), but a score near the 0.5 `unknown` cut-off can flip.
* Parity: detection IoU >= 0.995, SAM embedding difference <= 1e-6, mask areas within 2 %.
* Cost: ~1.1 s of every launch is model loading. One tile takes 1.2 s vs 0.16 s in-process
  (persistent container); 40 tiles take 7.1 s vs 6.8 s, so there is no CPU speed-up, only
  one engine for the model code. The container is therefore kept alive between calls.
* The COCO RF-DETR is not cell-trained, so parity says nothing about cell accuracy; this waits
  for the Geti models.

Observability: each step records the generated pipeline string(s), frame count and time
(`engine_trace`, with paths masked); the UI shows an engine badge on the DAG node and
`/api/health` reports the active engine. If DL Streamer is missing or fails, the skill raises
`SkillUnavailable` and the executor falls back to the in-process path, so a run still completes.

## 7. Guardrails (ITEP-96807)

| Layer | Where | Checks | On failure |
|---|---|---|---|
| L0 files | upload endpoint | safe filename, extension allow-list (PNG, JPEG, TIFF, zipped OME-Zarr, DICOM, MP4 / AVI), magic bytes (MP4 `ftyp`, AVI `RIFF....AVI `), size, zip-slip / symlink / bomb ratio / member count, pixel budget, video frame cap (header-only probe), session-confined paths, probe | 400 + `upload_rejected` audit |
| L1 text | `InputGuardrailPlugin` | NFKC + control/bidi chars, length, prompt-injection and shell/SQL/path patterns, PHI redaction (email, phone, SSN, MRN, DOB, patient name) | refusal / redaction |
| L2 safety | plugin -> OVMS | Qwen3Guard-Gen-0.6B (when served); otherwise logged as `warn` | refusal |
| L3 scope | plugin | LLM JSON judge (`<user_request>` treated as data) + deterministic rules; dangerous rule hits override the LLM; low confidence -> refuse | refusal with scope help |
| L4 image | image-inspect | VLM "is this microscopy?" (when served) | warning in report |
| Tools | `ToolPolicyPlugin` | LLM agents only get read-only `load_skill*`; unknown tools/skills blocked; per-invocation tool budget; only `references/` resources readable (no absolute or `..` paths); execution only via the validated plan | blocked + `tool_blocked` audit |
| Plan | validator | known skills, port types, acyclic, format compatibility, node/tile limits, param schema | re-plan / rules fallback |
| Untrusted metadata | prompts | filenames and OME metadata go through `quote_untrusted` before entering a prompt | - |

## 8. Human in the loop

ADK `RequestInput` interrupts are used for (a) channel mapping on images with more than 3
channels (suggests nuclear + highest-signal markers, e.g. CD3/CD20/DAPI), (b) plan
approval (on by default in the UI) and (c) result review (ITEP-96812, on by default in the
UI, `review_results` on the session): "Accept" stores the plan in memory; feedback such as
"use stardist instead" is screened by the input guardrails together with the original
request and re-plans (at most `MICRO_REVIEW_MAX_ROUNDS`, default 2). Resume posts an `adk_request_input` FunctionResponse.
All side effects run in child nodes, so they are not repeated when the workflow resumes.

## 9. Memory (ITEP-96809)

* Template memory: every successful plan (accepted by the user when the review step is on)
  is stored under an intent signature (`task|format|flags`) and recalled before the LLM is
  called, so repeat requests skip planning. Recalled plans are re-validated. "replan"
  forces a fresh plan.
* Named workflows: "save this workflow as X" and "run workflow X", plus a REST CRUD.
* Both are stored as ADK skill folders (ITEP-96806/96809): `var/workflow_skills/saved/<name>/`
  and `var/workflow_skills/learned/<signature>/`, each a `SKILL.md` (frontmatter name,
  description, metadata, step list) plus `references/plan.json`; loadable with ADK
  `load_skill_from_dir`. Names are slugged (kebab-case, at most 64 chars, no path traversal);
  writes are atomic. A legacy `workflow_memory.json` is migrated once on start-up.
* Sessions: ADK `SqliteSessionService` (`var/sessions.db`).

## 10. Deployment

`deploy/docker-compose.yaml`: OVMS (`openvino/model_server:latest-gpu`, `/dev/dri`) +
app container (FastAPI serving the built UI). Bare-metal: Python 3.12 venv + `ui/dist`.
The optional profile `metrics` adds the HLS `intel/hl-ai-metrics-collector` container
(section 10.1). See [README](../README.md).

The DL Streamer engine (section 6.2) is tried on bare metal: it launches its own local
container through Docker. The Compose file does not wire it yet, so the Compose deployment
runs the default in-process engine.

### 10.1 Metrics and UI (aligned with the HLS AI Suite)

```mermaid
flowchart LR
  subgraph Host
    HC["intel/hl-ai-metrics-collector<br/>(profile metrics, privileged)<br/>qmassa GPU, PCM power, sar CPU, NPU"]
    SYS["sysfs / procfs<br/>RC6, npu_busy_time_us, RAPL"]
  end
  subgraph App["microscopy agent (FastAPI)"]
    M["metrics.py<br/>SystemCollector (1 s ring buffer)<br/>AppMetrics (from audit stream)"]
    AU[AuditLog.write] --> M
  end
  HC -- "/metrics, /platform-info<br/>MICRO_METRICS_URL" --> M
  SYS -- "built-in fallback" --> M
  M -- "/api/metrics, /api/platform-info,<br/>/api/metrics/app" --> UI["React UI<br/>Configuration / Pipeline Performance /<br/>Resource Utilization (Chart.js)"]
```

* The JSON contract is the HLS metrics-collector one, so the panels and any HLS aggregator
  can read this app the same way as the other HLS use cases.
* Application KPIs come from the audit records already written for traceability (`step`,
  `pipeline_end`, `llm_call`, `guardrail`, `plan`). There is no second instrumentation path.
* UI layout and branding follow `multi_modal_patient_monitoring/services/ui`: a 72 px Intel-blue
  header with the brand slot, a white top panel, a collapsible right panel with accordions,
  Intel-blue footer, IntelOne fonts (system fallback) and the same chart colours.

## 11. Traceability

See [STORY_MAP.md](STORY_MAP.md) for the full ticket -> component -> evidence table.
Low-level details: [LLD.md](LLD.md).
