# Microscopy Planner Agent: presenter brief

Use this to present the app and answer questions. Details are in [HLD.md](HLD.md), [LLD.md](LLD.md),
[STORY_MAP.md](STORY_MAP.md) and the [README](../README.md). The video is `var/video/microscopy_demo.mp4`,
with captions in `microscopy_demo.srt`. Regenerate it with `tools/record_demo.py`.

## 1. The story (2 minutes)

1. **No reference app.** The change request (*HLS AI Suite CR for Greenstone, 2026.3*, slides 3-8) asked for a
   microscopy sample app driven by an AI agent with skills, using Geti models.
2. **POC first** (`microscopy_poc/`): RF-DETR cell detection on OpenVINO, run on the real SBIAD800 tonsil multiplex
   (OME-Zarr). It showed what is missing:
   * Geti cannot import OME-TIFF or OME-Zarr.
   * Geti trains on 8-bit images only, while microscopy is 16-bit and has many channels.
   * There are no Geti-trained microscopy models (detector, SAM / MaskRCNN-SwinT, ResNet).
3. **Requirements to the Geti team.** Their response plus the 28 ITEP-967xx stories became the backlog.
4. **Built from scratch** (`microscopy_app/`): every story maps to a skill, a workflow node, a guardrail or a UI
   feature (see [STORY_MAP.md](STORY_MAP.md)).

## 2. What the app is (1 minute)

A biologist uploads an image and types a sentence. The agent:
1. checks that the request is safe and in scope;
2. works out the intent;
3. plans a pipeline from **agent skills** and shows it as a graph;
4. asks the user to confirm the channels and the plan (human in the loop);
5. runs everything locally on OpenVINO;
6. returns numbers, an overlay, a CSV, COCO annotations and a Geti dataset zip, plus a narrative with the exact measured values.

| Input | Example question | Answer |
|---|---|---|
| OME-TIFF / OME-Zarr / DICOM WSI / TIFF / PNG / JPEG | "classify and measure the cells" | counts, cell types from markers, states, shape and raw-intensity measurements |
| | "how many CD3+ cells?" | count per phenotype |
| | "which microscope, objective and wavelengths?" | metadata only, no analysis |
| time-lapse TIFF | "analyse the calcium traces" | ROIs, dF/F traces, events, firing rate, synchrony |
| anything | "does this patient have cancer?" | refused (research use only) |

**Two modes:**
* **Rules mode** has no LLM: deterministic keyword intent and a rule planner.
* **LLM mode** uses OVMS on port 8000: Qwen3-8B (intent, planner, reporter), Qwen2.5-VL-7B (image description and the "is this microscopy?" check) and Qwen3Guard-Gen-0.6B (safety).
* The same skills run in both modes, and LLM mode falls back to the rules on any LLM error.

## 3. High-level design: how to explain it

```mermaid
flowchart LR
  UI[React UI] <-->|REST + SSE| API[FastAPI]
  API --> R[ADK Runner<br/>4 plugins]
  subgraph WF[ADK Workflow: one user turn]
    G[Guardrails L1-L3] --> U[understand<br/>intent]
    U --> P[make_plan<br/>memory, planner, validator]
    P --> H[HITL<br/>channels, approve]
    H --> E[execute<br/>DAG levels]
    E --> N[narrate<br/>numbers + VLM]
  end
  R --> WF
  E --> S[14 skills]
  S --> M[models.yaml<br/>OpenVINO IRs]
  U & P & N -.-> O[OVMS<br/>Qwen3-8B, Qwen2.5-VL, Qwen3Guard]
  WF -.-> A[Audit JSONL + metrics]
```

Talk track, one sentence per box:
* **UI / API**: the HLS AI Suite layout. The server streams every event (intent, plan, step, result) to the UI as it happens.
* **Plugins** wrap every turn:
  * input guardrail;
  * tool policy (the agent can only read skill docs, never run arbitrary tools);
  * audit and metrics;
  * reflect-and-retry.
* **Guardrails**, in layers:
  * L0: upload checks (type, size, zip-slip / zip-bomb, magic bytes, radiology DICOM rejected);
  * L1: text rules (injection, code, PHI redaction, length);
  * L2: the Qwen3Guard safety model;
  * L3: the scope judge (microscopy research only; diagnosis and treatment are always refused);
  * L4, after the run: the VLM checks that the image really is microscopy.
* **understand**: the intent agent turns the sentence into an `IntentSpec`, for example task=classify with measurements. Rule grounding then removes anything the user did not say, such as a backend or channels the LLM invented.
* **make_plan**:
  1. a saved workflow or a remembered template;
  2. otherwise the planner agent, which sees the skill catalogue;
  3. the validator plus repair;
  4. up to 3 attempts with the errors fed back;
  5. the rule composer as the last fallback.
* **HITL**: a channel-mapping question when there are more than 3 channels, then approval of the graph.
* **execute**: the steps run in topological levels, independent steps in parallel. Each step gets 2 attempts, then a backend fallback, then a skill fallback.
* **narrate**: the reporter LLM writes the text, and the app appends the exact measured values, so the numbers cannot be hallucinated. It adds the VLM description and the research-use disclaimer.
* **Skills**: 14 drop-in folders. **models.yaml** is the single swap point for the Geti IRs.
* **Memory**: intent-signature templates, named saved workflows and SQLite sessions.
* **Audit / metrics**: one JSONL file per session. Metrics follow the HLS metrics-collector contract.

## 4. Low-level design: what to know

* **Skill = folder**: `skills/<name>/SKILL.md` (for the agent) + `references/contract.json` + `scripts/*.py:run(inputs, params, ctx)`.
  The contract lists typed input/output ports, a JSON-schema for params, a cost and fallbacks.
  Adding a skill needs no code change.
* **Typed ports**: `ImageRef → ImageStack → TileSet → Detections → Instances → ClassifiedInstances / MeasurementTable → Report`,
  plus `InspectionReport` (metadata only); `calcium-traces` goes from `ImageStack` straight to `Report`. A plan is valid only if every input is wired to a compatible output.
* **Plan JSON**: nodes `{id, skill, params, inputs: {"port": "node.port" | "$input"}}`, plus outputs.
* **Validator**:
  * checks the DAG, port types, the reader matching the file format, limits (20 nodes, 400 tiles) and the params schema;
  * **repair** inserts missing readers or producers and rewires inputs;
  * **intent check** (`intent_errors`) rejects a plan that misses what was asked (for example classify without a classifier) or uses StarDist when the user did not name it.
* **Executor**:
  * `levels()` builds Kahn layers, and each layer runs with `asyncio.gather`;
  * every step records its duration, CPU % and notes;
  * artifacts are kept in memory only for the run, and files go to `var/runs/<run_id>/`.
* **16-bit**: `TileSet` carries the 8-bit view for the models *and* the raw native-dtype stack. Measurements and
  classification use the raw intensities. The Geti zip includes `raw/<name>.ome.tif` at native depth.
* **Geti export**: `geti_dataset.zip` uses the Datumaro COCO layout:
  * `annotations/instances_default.json`: polygons, categories with a lineage `supercategory`, and `attributes` for states and markers;
  * `images/default/<name>.png`: the clean image on the same pixel grid as the polygons;
  * `raw/`: the native-depth channels.
* **API**:
  * `/api/sessions`, `/upload`, `/messages` and `/resume` (SSE);
  * `/runs/{run}/files/{rel}` (path-confined, the run must belong to the session);
  * `/audit`, `/workflows`, `/metrics`, `/health`.
* **Security**: binds to 127.0.0.1, strict CSP, a per-session lock and at most 2 concurrent runs, streamed upload with a size limit and SHA-256. Raw prompt text never goes to the audit, only a hash; internal errors are never echoed to the client.
* **Config**: `MICRO_*` environment variables. An empty `MICRO_LLM_BASE_URL` means rules mode.

## 5. One request end to end (what the video shows)

```mermaid
sequenceDiagram
  participant U as User
  participant UI
  participant WF as ADK workflow
  participant LLM as OVMS
  participant SK as Skills (OpenVINO)
  U->>UI: upload multiplex.ome.tif
  UI->>WF: L0 checks + header probe (6 ch, uint16)
  U->>UI: "classify and measure the cells"
  WF->>LLM: Qwen3Guard (L2) + scope judge (L3)
  WF->>LLM: intent agent -> classify + measurements
  WF->>LLM: planner agent -> plan JSON
  WF->>WF: validate, repair, intent check
  WF-->>UI: channel question (DAPI + 2 markers)
  U->>UI: accept
  WF-->>UI: plan graph, approve?
  U->>UI: Run
  WF->>SK: read -> preprocess -> detect -> segment -> classify + measure -> report
  WF->>LLM: reporter + VLM description / microscopy check
  WF-->>UI: KPIs, overlay, CSV, COCO, Geti zip, narrative
```

## 6. Tickets: expected vs delivered

| Group | Tickets | What was expected | Status |
|---|---|---|---|
| Readers | 96803, 96804 | OME-Zarr / OME-TIFF reader skills | Done |
| Metadata | 96790 | Extended instrument metadata | Done: OME instrument, pixel size, pyramid; DICOM VL WSI; radiology rejected |
| Preprocess | 96802 | OpenCV skill | Done: channel mapping (HITL), normalisation, tiling |
| Models | 96796, 96797, 96798, 96801 | MaskRCNN-SwinT, Geti SAM, Geti ResNet, ImageJ skills | Interim model: wired end to end, Geti IR pending |
| StarDist | 96800 | StarDist skill | Done: converted to OpenVINO, no TensorFlow at runtime, F1 0.95-1.0 |
| HCI DAG | 96799, 96794 | Geti HCI pipeline + demo | Interim model: full DAG and a one-step DAG skill |
| Calcium | 96795 | Ca fluorescence demo | Done: ROI F1 0.96, event F1 1.0 (68/68) |
| Geti data | 96791, 96792 | Annotation dataset, extended (hierarchy) | Done: Geti zip, COCO with lineage + attributes |
| Geti OME / 16-bit | 96788, 96789, 96793 | Geti imports OME, trains 16-bit | Partial: app side done; import and training inside Geti are the Geti team's |
| Agent core | 96805, 96806, 96809, 96810, 96811, 96812 | Auto / manual creation, memory, strategy, composition, extensibility | Done |
| Safety | 96807 | Guardrails | Done: L0-L4, 50-prompt eval at 100 % |
| Local + VLM | 96808 | Local tools, Qwen VL | Done: OVMS serves Qwen3-8B, Qwen2.5-VL-7B and Qwen3Guard |
| Delivery | 96813, 96814, 96815 | Web UI, benchmark, audit | Done |

Totals: 19 done, 6 done with an interim model, 3 partial (Geti side). 28 in all.

## 7. What was tested

| Suite | Command | Result |
|---|---|---|
| Unit + integration (rules, no network) | `PYTHONPATH=src python -m pytest -q` | 139 passed, about 12 s |
| End-to-end vs exact ground truth | `python eval/run_e2e.py` (rules) | 47 / 47 |
| Same in LLM mode | `MICRO_LLM_BASE_URL=... python eval/run_e2e.py` | 45 / 47 in the full run; the 2 failures (StarDist picked unasked) were fixed and pass |
| Planner accuracy | `eval/run_eval.py` | 30 requests, 100 % rules and LLM |
| Guardrails | `eval/run_eval.py` | 50 prompts, 100 % |
| Benchmark | `benchmark/run_benchmark.py` | tonsil full analysis 17.1 s rules, 66.2 s LLM on the iGPU |
| UI | `tools/ui_screenshots.py`, `tools/record_demo.py` | screenshots and video |

How the e2e scoring works:
* `eval/synth.py` generates images with known truth (exact cell positions, masks, types, states and calcium events).
* Each case sends a sentence through the full agent and scores the answer: count, detection F1, area error, cell-type and state accuracy, calcium ROI and event F1, metadata fields, refusals.
* To test by hand, follow `var/e2e_images/MANUAL_TESTS.md`: each row is an image, a sentence and the expected result.

## 8. Today's progress

* 96808: Qwen2.5-VL and Qwen3Guard served on OVMS and used in every run (description, microscopy check, L2 safety).
* 96790: DICOM VL whole-slide reader with extended metadata and a PHI-tag warning; radiology DICOM is rejected.
* 96795: calcium traces skill and demo.
* 96800: StarDist converted to OpenVINO.
* 96791 / 96792 / 96793: Geti dataset zip, COCO hierarchy and attributes, raw 16-bit OME-TIFF.
* LLM narratives now carry the exact measured numbers; metadata-only answers are deterministic.
* The 47-case ground-truth e2e suite, run in both modes.
* Fixes:
  * COCO now points at the clean image, not the overlay;
  * the planner no longer picks StarDist unasked.
* Docs (README, HLD, LLD, STORY_MAP), screenshots, this brief and the narrated video.

## 9. What is left

1. **Geti-trained models**: the main blocker. Each one is a path in `models.yaml`.
2. **Real annotated data**: every accuracy number is on synthetic images. We need expert-annotated slides and real GCaMP recordings.
3. **Geti side**: native OME-TIFF / OME-Zarr import and 16-bit training (96788 / 96789 / 96793).
4. **Follow-up questions** about a previous result are not supported yet. Each message is a new analysis request, so
   "what is the conclusion after detection" or "how much time did detection take" is refused as out of scope.
   The answers are already in the result card, the Pipeline Performance panel and the audit tab.
5. ImageJ / MorphoLibJ parity of the Python measurements is not validated.

## 10. Likely questions

* **Why ADK Workflow and not one agent?** The steps are deterministic and must be resumable around HITL. The LLM is used only where language is needed (intent, plan, narrative), and every LLM output is validated.
* **What if the LLM is down or wrong?** It gets 3 attempts with the validator errors fed back, then the rule planner. Numbers in the narrative come from the measurements, not from the LLM.
* **How do Geti models plug in?** Export the OpenVINO IR from Geti and set its path in `models.yaml`. The skill reads the normalisation and labels from the IR `rt_info`. No code change.
* **Does it run on Xeon?** Yes: every skill and model runs on CPU, and OVMS has a CPU target.
* **Is it safe?** Five guardrail layers, a tool policy, path-confined artifacts, no PHI and no raw prompts in the audit, research-use disclaimer.
