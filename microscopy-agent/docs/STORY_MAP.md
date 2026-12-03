# Microscopy story map and traceability

Source: *HLS AI Suite - Change Request for Greenstone, 2026.3 CR* (product concept deck,
slides 3-8) plus the ITEP-967xx Jira stories. Application: `microscopy_app/`.

Status key:
* **Done**: implemented and covered by tests, eval or screenshots.
* **Done (interim model)**: implemented end to end; the production Geti model slots in through `models.yaml` when delivered.
* **Partial**: app-side part done; part of the story is external or not yet built.
* **Not started**.

## Story map

```mermaid
flowchart LR
  subgraph Ingest["1. Ingest"]
    S3[96803 OME-Zarr reader]:::done
    S4[96804 OME-TIFF reader]:::done
    G1[96788 / 96789 Geti OME support]:::part
    G3[96790 Extended metadata + DICOM]:::done
  end
  subgraph Understand["2. Understand + guard"]
    GR[96807 Guardrails]:::done
    ST[96810 Workflow strategy]:::done
    AU[96805 Auto creation]:::done
  end
  subgraph Compose["3. Compose"]
    CO[96811 Composition]:::done
    MA[96806 Manual workflow]:::done
    ME[96809 Workflow memory]:::done
    EX[96812 Extensibility / retry]:::done
  end
  subgraph Skills["4. Execute skills"]
    CV[96802 OpenCV]:::done
    MR[96796 MaskRCNN-SwinT]:::interim
    SA[96797 Geti SAM]:::interim
    RN[96798 Geti ResNet]:::interim
    IJ[96801 ImageJ seg+class]:::interim
    SD[96800 StarDist]:::done
    DAG[96799 HCI DAG skill]:::interim
    LX[96808 Local exec + VLM]:::done
  end
  subgraph Deliver["5. Deliver + observe"]
    UI[96813 Web UI]:::done
    BM[96814 Benchmark]:::done
    AD[96815 Audit]:::done
    AN[96791 / 96792 Annotation export]:::done
    D16[96793 16-bit]:::part
  end
  subgraph Demos
    HCI[96794 HCI DAG demo]:::interim
    CA[96795 Ca fluorescence demo]:::done
  end
  Ingest --> Understand --> Compose --> Skills --> Deliver
  classDef done fill:#1f6f3f,color:#fff
  classDef interim fill:#2c5d8f,color:#fff
  classDef part fill:#8a6d1d,color:#fff
  classDef todo fill:#6b2b2b,color:#fff
```

## Feature requests (deck slides 4-5)

| Category | Priority | Feature | Where |
|---|---|---|---|
| Sample app | P1 | Biologist workflow via DAG with user OME-Zarr / OME-TIFF | Typed DAG composer + executor, DAG view in UI; `geti-hci-dag` one-step skill |
| Sample app | P1 | AI agent executing an extensible list of workflows via agent skills | ADK Workflow + Skills (`skills/*/SKILL.md`), before/after (input vs overlay) in UI |
| Sample app | P1 | Curated agent skills per PRD, prompt + feedback loop | 14 skills; HITL channel mapping + plan approval |
| Sample app | P1 | Dependency: Geti OME-TIFF / OME-Zarr + metadata | External (Geti team); app ingests both and exports COCO for Geti |
| Sample app | P3 | Benchmark: agent and DAG latency, tool latency, CPU % | `benchmark/run_benchmark.py`, `AuditMetricsPlugin` |
| Platform | P2 | Enabled on Xeon CPU | All skills and OpenVINO models run on CPU; OVMS has a CPU target |
| Dev experience | P2 | Install, setup, run, OS clearly defined | [README](../README.md), `deploy/docker-compose.yaml` |

## Ticket traceability

| Ticket | Title (deck) | Pri | Status | Implementation | Evidence |
|---|---|---|---|---|---|
| ITEP-96794 | Advance the Art of Possible with Geti via HCI DAG Demo | P2 | Done (interim model) | read -> preprocess -> detect -> segment -> classify -> measure -> report; `geti-hci-dag` | `test_workflow.py`, `rules_03_result.png`, benchmark `tonsil_full` |
| ITEP-96795 | Ca Fluorescence / Waveform DAG Demo | P4 | Done (classical + video v1) | `calcium-traces` skill: T-axis TIFF / OME-TIFF **or MP4 / AVI video** -> ROIs (max-projection + watershed, or StarDist OpenVINO on the mean projection when the user names StarDist) -> dF/F (running 20th-pct F0) -> transients (`find_peaks`, MAD noise) -> rate, amplitude, synchrony; `traces.png`, `traces.csv`, `events.csv`, **annotated `overlay.mp4` + animated `overlay.webp` preview** (ROIs red while firing); a video upload is always planned as calcium-traces; single-frame images get a clear plan error | e2e C01-C05, V01-V03 (synthetic GCaMP, 24 cells / 68 events: ROI F1 0.96 watershed / 1.0 StarDist, active/silent 100 %, event F1 1.0 TIFF; same movie as lossy 8-bit MP4 passes the same thresholds) |
| ITEP-96788 | OME-Zarr Support (Geti) | P2 | Partial (app side done) | App: zipped OME-Zarr upload (zip-slip/bomb safe), multiscale level select; exported datasets carry the source channels. Native OME-Zarr import inside Geti is a Geti-team item | `test_guardrails.py`, e2e Z01 |
| ITEP-96789 | OME-TIFF Support (Geti) | P2 | Partial (app side done) | App: OME-XML channels, series/level/z/t, BigTIFF; `raw/*.ome.tif` in the Geti zip. Native OME-TIFF import inside Geti is a Geti-team item | `test_workflow.py` (5-ch uint16), `test_geti_dataset_export` |
| ITEP-96791 | Annotation Dataset Generation (Geti) | P2 | Done | `results-report` writes `geti_dataset.zip` in the Geti / Datumaro COCO layout (`annotations/instances_default.json`, `images/default/<name>.png` = the clean image on the same pixel grid as the polygons) plus `annotations.coco.json` + `image.png`. Labels are predictions: review in Geti before training | `test_geti_dataset_export` |
| ITEP-96793 | 16-bit depth training (Geti) | P2 | Partial (app side done) | Native dtype kept end to end; the Geti zip adds `raw/<name>.ome.tif` with every channel at native depth (uint16) on the annotation grid. Training on 16-bit is Geti's | `test_geti_dataset_export` (uint16 round trip), CSV `mean_intensity_raw_*` |
| ITEP-96790 | Extended Scientific Instrument Metadata | P3 | Done | Probe + inspect: dims, dtype, channels, physical pixel size, pyramid levels, OME instrument (objective, NA, wavelengths); DICOM VL WSI (tiled frames, optical paths, scanner, PHI-tag warning, radiology rejected) | `test_dicom_*`, e2e W01-W04 |
| ITEP-96792 | Extended Annotation Dataset Generation | P3 | Done | COCO categories with lineage `supercategory`; per-annotation `attributes` (lineage, positive markers, multi-label states, ambiguity). Configurable export from the request ("export only T cells with channels DAPI and CD3 including lineage and measurements"): classes (matched on label, lineage level or state), raw channels, attributes (incl. joined measurements); recorded in `summary.json` and COCO `info.export` | `test_geti_dataset_export`, `test_configurable_export_filters_classes_channels_attributes`, `test_export_spec_parsing`, e2e EX1, M* phenotype / state accuracy |
| ITEP-96796 | MaskRCNN-SwinT Agent Skill | P2 | Done (interim model) | `cell-segmentation` backend `maskrcnn_swint` slot; interim classical segmenter. Open MaskRCNN-SwinT stand-in deferred (decision 2026-12-02) | `models.yaml` |
| ITEP-96797 | Geti SAM Model Agent Skill | P2 | Done (open model) | `cell-segmentation` backend `microsam`: micro-sam `vit_b_lm` (CC BY 4.0) as OpenVINO encoder + box-prompt decoder IRs (`tools/convert_microsam.py`), 1024 px windows, batched boxes; selected by "SAM / micro-sam / segment anything". `geti_sam` slot kept for the Geti export | converter check: mask IoU 0.97 / 0.94 vs published masks; `test_microsam_box_prompt_masks_the_cell` |
| ITEP-96798 | Geti ResNet Model Agent Skill | P2 | Done (open model, blood smears) | `cell-classification` backend `resnet`: ResNet-18 trained on MedMNIST BloodMNIST (8 blood-cell types, `tools/train_resnet_bloodmnist.py`), context crop per box, `unknown` below `min_score`; selected by "ResNet / blood smear / white blood cells". `geti_resnet` slot kept | `test_resnet_bloodmnist_classifier_on_test_split`; see [UNDERSTANDING.md](UNDERSTANDING.md) section 5 for the domain caveat |
| ITEP-96799 | Geti HCI DAG pipeline execution | P2 | Done (open models) | `geti-hci-dag` skill (whole DAG as one skill, the "DCI agent"); used only when explicitly requested; `segmentation_backend` / `classification_backend` params route to micro-sam / ResNet | planner eval P10, `test_compose_sets_open_model_backends` |
| ITEP-96800 | StarDist Segmentation Agent Skill | P2 (P4 in Jira) | Done | `stardist-segmentation`: StarDist 2D_versatile_fluo converted to OpenVINO (`tools/convert_stardist.py`), tiled inference, star-convex polygon NMS in Python (no TensorFlow at runtime). Chosen when the user names StarDist; replaces detect + segment; works on PNG, OME-TIFF and OME-Zarr | `test_e2e_stardist`, e2e SD1-SD4 (F1 0.95-1.0; SD4 = OME-Zarr) |
| ITEP-96801 | ImageJ Segmentation & Classification | P2 | Done (interim model) | `morphology-measure` (area, perimeter, circularity, solidity, eccentricity, raw intensity) in Python; MorphoLibJ parity not validated | CSV |
| ITEP-96802 | OpenCV Agent Skill | P2 | Done | `opencv-preprocess`: channel mapping (HITL), percentile normalisation, grid tiling | `rules_01_plan_and_channel_prompt.png` |
| ITEP-96803 | OME-Zarr Image Reader Agent Skill | P2 | Done | `ome-zarr-reader` | eval (zarr cases) |
| ITEP-96804 | OME-TIFF Image Reader Agent Skill | P2 | Done | `ome-tiff-reader` | `test_workflow.py` |
| ITEP-96806 | Workflow Creation Manual | P2 | Done | "save this workflow as X" / "run workflow X", REST `/api/workflows`, UI saved list; plans are validated + repaired; saved as ADK skill folders (`SKILL.md` + `references/plan.json`) | `test_workflow.py`, `test_api.py`, `test_memory.py` |
| ITEP-96807 | Workflow Guardrails | P2 | Done | L0 files, L1 text, L2 safety model (when served), L3 scope judge, tool policy, plan validator | guardrail eval (50 cases), `rules_04_refusal.png` |
| ITEP-96808 | Local Execution for Tools (+ Qwen2-VL) | P2 | Done | All tools local (OpenVINO + OVMS on host). OVMS serves Qwen3-8B (planner), Qwen2.5-VL-7B (image description + "is this microscopy?" check in every report) and Qwen3Guard-Gen-0.6B (L2 safety). Video: MP4 / AVI upload (container magic check, header-only probe, 20 000-frame and 400 M-voxel caps), decoded locally with OpenCV | `/api/health`: `guard_served: true`, `vlm_served: true`; LLM-mode e2e N08 (VLM description), R02 / R05 (photo flagged `not_microscopy`); `test_video_sniff_and_probe`, `test_calcium_traces_on_video_writes_annotated_video` |
| ITEP-96809 | Workflow Memory | P2 | Done | Intent-signature templates (learned skills, stored after the user accepts the result when review is on) + saved workflows as `SKILL.md` folders loadable by ADK `load_skill_from_dir` + SQLite sessions | `test_workflow.py`, `test_memory.py` |
| ITEP-96810 | Workflow Strategy (intent -> skill lookup -> orchestrate) | P2 | Done | `understand` -> `make_plan` -> `orchestrate` ADK nodes | planner eval |
| ITEP-96811 | Composition from Agent Skills | P2 | Done | Typed ports, backward chaining, repair, parallel levels | `test_planner.py` |
| ITEP-96813 | Accessibility (Web UI) | P2 | Done | FastAPI + SSE + React UI in the HLS AI Suite layout (Intel header/footer, top panel, accordions, Guide modal, metrics tab) | `test_api.py`, screenshots |
| ITEP-96814 | Benchmark Data | P2 | Done | Per-stage latency, CPU %, RSS, LLM latency + tokens. Tonsil full analysis: 17.1 s rules, 66.2 s LLM on MTL iGPU (README section 6). Live metrics: HLS metrics-collector contract (`/api/metrics`, `/api/platform-info`) with built-in sampler or proxied `intel/hl-ai-metrics-collector`, plus pipeline/LLM/guardrail KPIs (`/api/metrics/app`) | `benchmark/results/`, `test_metrics.py` |
| ITEP-96815 | Audit | P2 | Done | Per-session JSONL; UI audit tab | `rules_05_audit.png` |
| ITEP-96805 | Workflow Automatic Creation | P3 | Done | LLM planner with SkillToolset + validator feedback loop + rules fallback | planner eval |
| ITEP-96812 | Workflow Execution Extensibility | P3 | Done | Drop-in skill folders; per-step retry, backend fallback, skill fallbacks, re-plan; "are the results acceptable?" review after each run: accept, or give feedback that is guardrail-screened and re-plans (max 2 rounds) | `test_planner.py`, `test_review_*` in `test_workflow.py`, executor notes |

## Open items / blockers

1. **Geti-trained models** (detector, SAM / MaskRCNN-SwinT, ResNet): the main blocker. The slots are wired; set the paths in `models.yaml` once the IR is exported.
2. Evaluation images are synthetic with exact ground truth (`eval/synth.py`, 52 e2e cases). Real expert-annotated slides (and real GCaMP recordings / videos for 96795) are still needed to claim biological accuracy. Video v1 has no motion correction and the annotated MP4 uses the mp4v codec (desktop players; the browser shows the WebP preview) because the bundled OpenCV has no H.264 encoder.
3. **Independent planner queries**: `eval/harvest_prompts.py` pulls real user requests from `var/sessions.db` (PHI-redacted, de-duplicated, minus the developer-written cases) into `eval/harvest/candidates.jsonl` with empty labels; `run_eval.py --planner-cases / --guardrail-cases` scores the labelled rows. Needs pilot users + a domain expert to label; this machine has only 12 new requests, mostly demo traffic.
4. **Xeon numbers**: `bash benchmark/xeon_bench.sh` (venv, synthetic data, rules mode, CPU flags incl. AVX-512 / AMX in the system JSON) is ready; needs a Xeon host. The laptop CPU-only run is a proxy, not a Xeon result.
5. Geti-side support for native OME-Zarr / OME-TIFF import and 16-bit training is owned by the Geti team (96788 / 96789 / 96793). The app produces datasets for both today's 8-bit import and a 16-bit pipeline.
