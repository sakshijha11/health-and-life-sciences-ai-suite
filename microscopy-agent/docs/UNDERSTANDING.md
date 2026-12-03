# Microscopy agent: how it works (orientation guide)

A short guide for anyone picking up the app: what the agent does, what an "agent skill" is here,
what the P2 tickets ITEP-96796..96809 mean and where the "DCI agent" (the Geti HCI DAG) fits.
Details live in [HLD.md](HLD.md), [LLD.md](LLD.md) and [STORY_MAP.md](STORY_MAP.md).

## 1. What the application does

A biologist uploads a microscopy image (OME-Zarr, OME-TIFF, TIFF, PNG / JPEG, DICOM WSI or an
MP4 / AVI calcium movie) and types a request in plain English ("count the nuclei using DAPI",
"classify the white blood cells in this smear, segment with SAM"). The agent:

1. screens the request (guardrails),
2. works out the intent (task, channels, model choices),
3. builds a typed pipeline (DAG) out of agent skills,
4. validates it, asks for approval / channel mapping if needed,
5. runs it locally (OpenVINO on CPU / GPU, no cloud),
6. returns an overlay image, CSV / JSON tables, a COCO / Geti dataset and a narrative,
7. records everything in an audit log and remembers accepted plans.

```mermaid
flowchart LR
  UI[React UI] -->|upload + prompt| API[FastAPI + SSE]
  API --> GR[Guardrails L0-L3]
  GR --> IN[Intent<br/>LLM Qwen3-8B or rules]
  IN --> MEM{Memory hit?}
  MEM -- yes --> VAL
  MEM -- no --> PL[Planner<br/>LLM + SkillToolset<br/>or rules compose]
  PL --> VAL[Validator + repair]
  VAL --> HITL{{Channel mapping /<br/>approval}}
  HITL --> EX[Executor<br/>DAG levels, retry,<br/>backend fallback]
  EX --> SK[(skills/*/scripts)]
  SK --> MD[(models.yaml<br/>OpenVINO IRs)]
  EX --> REP[Report + narrative]
  REP --> UI
  EX --> AUD[(Audit JSONL<br/>metrics)]
```

Two modes, same runtime: **LLM mode** (OVMS on :8000 serving Qwen3-8B planner, Qwen2.5-VL,
Qwen3Guard) and **rules mode** (`MICRO_LLM_BASE_URL` empty: keyword intent + deterministic
composition). If the LLM fails, the request still completes in rules mode.

## 2. What an "agent skill" is

A skill is a self-describing folder. The planner only ever sees the description and the
contract; the executor only ever calls the entrypoint with typed artifacts.

```
skills/cell-segmentation/
  SKILL.md                    # frontmatter: name, description (what/when), license, tickets
                              # body: backends, params, outputs, caveats (read by the LLM via load_skill)
  references/contract.json    # machine contract (validated at start-up)
  scripts/segment.py          # run(inputs, params, ctx) -> {port: artifact}
```

`contract.json` fields:

| Field | Meaning |
|---|---|
| `entrypoint` | `scripts/<file>.py:run` (must stay inside the folder) |
| `status` | `available` or `planned` (planned skills are listed, never executed) |
| `inputs` | port name -> accepted types (`TileSet`, `Detections`, `Instances`, ...) + `required` |
| `outputs` | port name -> type produced |
| `params` | JSON schema; the validator rejects unknown / out-of-range params |
| `fallbacks` | skills to try if this one fails (executor) |
| `cost` | used by backward chaining to prefer cheaper producers |

How skills turn into a pipeline:

* **Composition (ITEP-96811)**: the goal (e.g. `ClassifiedInstances` + `Report`) is chained
  backwards through the typed ports: `results-report` needs `ClassifiedInstances`, produced by
  `cell-classification`, which needs `Instances` -> `cell-segmentation` -> `Detections` ->
  `cell-detection` -> `TileSet` -> `opencv-preprocess` -> `ImageStack` -> a reader chosen by format.
* **LLM planning (ITEP-96805)**: the planner agent reads skills through ADK `SkillToolset`
  (read-only `load_skill`), proposes a plan in JSON, the validator returns errors, up to 3
  attempts, then the rules plan is used.
* **Execution (ITEP-96812)**: nodes run level by level (parallel within a level), with retry,
  then `backend: auto` fallback, then contract fallbacks. Every step records status, timing,
  CPU % and notes ("backend fallback -> auto").
* **Models are data, not code**: `models.yaml` maps backend names to OpenVINO IRs. Dropping in
  a Geti-exported IR and setting its path switches `backend: auto` to it. The detector needs no
  code change. SAM and ResNet exports need a thin I/O adapter in their skill if their layout differs
  from the open stand-ins (see HLD section 6.1).

Adding a skill = add a folder with the three parts; the registry picks it up on start-up
(drop-in extensibility, ITEP-96812).

### The 14 skills

| Skill | Ticket | Does |
|---|---|---|
| ome-zarr-reader | 96803 | OME-Zarr (zipped) -> ImageStack, pyramid level select |
| ome-tiff-reader | 96804 | OME-TIFF / TIFF -> ImageStack, OME channels, pixel size |
| standard-image-reader | - | PNG / JPEG -> ImageStack |
| dicom-reader | 96790 | DICOM VL WSI -> ImageStack (PHI tags never exported) |
| opencv-preprocess | 96802 | channel mapping (HITL), normalisation, tiling -> TileSet |
| cell-detection | 96794 | boxes: classical Otsu-watershed, or RF-DETR IR |
| cell-segmentation | 96796 / 96797 | masks per box: Otsu, **micro-sam** (open SAM), Geti SAM / MaskRCNN slots |
| stardist-segmentation | 96800 | StarDist OpenVINO, replaces detect + segment |
| cell-classification | 96798 | marker phenotypes, morphology classes, **ResNet-18 BloodMNIST**, Geti ResNet slot |
| morphology-measure | 96801 | area, perimeter, circularity, solidity, intensity (ImageJ-like) |
| results-report | 96791 / 96792 | overlay, CSV, JSON, COCO, Geti dataset zip |
| calcium-traces | 96795 | time-lapse / video -> ROIs, dF/F, events |
| image-inspect | 96808 | metadata, statistics, VLM description |
| geti-hci-dag | 96799 | the whole HCI DAG as one composite skill (section 4) |

## 3. P2 tickets ITEP-96796..96809

| Ticket | What it asks for | Where it lives | Status |
|---|---|---|---|
| 96796 MaskRCNN-SwinT skill | instance segmentation with MaskRCNN-SwinT | `cell-segmentation` backend `maskrcnn_swint` slot | slot wired, model **skipped for now** (decision 2026-12-02) |
| 96797 Geti SAM skill | SAM masks from detector boxes | `cell-segmentation` backend `microsam` (open micro-sam vit_b_lm) + `geti_sam` slot | open model working |
| 96798 Geti ResNet skill | per-cell classification | `cell-classification` backend `resnet` (open ResNet-18 BloodMNIST) + `geti_resnet` slot | open model working, blood smears only |
| 96799 Geti HCI DAG execution | run the full HCI pipeline as one agent action | `geti-hci-dag` skill | done (section 4) |
| 96800 StarDist skill | nucleus segmentation | `stardist-segmentation` (OpenVINO) | done |
| 96801 ImageJ seg + class | ImageJ-style measurements | `morphology-measure` (Python) | done, MorphoLibJ parity not validated |
| 96802 OpenCV skill | preprocessing | `opencv-preprocess` | done |
| 96803 OME-Zarr reader | read OME-Zarr | `ome-zarr-reader` | done |
| 96804 OME-TIFF reader | read OME-TIFF | `ome-tiff-reader` | done |
| 96805 Auto creation (P3) | LLM builds the workflow | planner agent + validator loop | done |
| 96806 Manual creation | user saves / reruns named workflows | "save this workflow as X", `/api/workflows` | done |
| 96807 Guardrails | input, scope, tool and plan safety | L0-L3 + tool policy + validator | done |
| 96808 Local execution (+VLM) | everything runs on the box | OpenVINO + OVMS | done |
| 96809 Workflow memory | reuse accepted plans | intent-signature templates + saved workflows as SKILL.md folders | done |

## 4. The "DCI agent" = Geti HCI DAG (ITEP-96799 / demo ITEP-96794)

"DCI" does not appear in Jira or in the code; it refers to the **Geti High-Content-Imaging
(HCI) DAG** skill, `skills/geti-hci-dag`.

**What it is.** A composite skill that runs the fixed HCI pipeline from the Geti concept deck
as a single agent action:

```mermaid
flowchart LR
  R[reader<br/>by format] --> P[opencv-preprocess] --> D[cell-detection<br/>RF-DETR / classical] --> S[cell-segmentation<br/>micro-sam / Otsu] --> C[cell-classification<br/>ResNet / markers / morphology] --> M[morphology-measure] --> O[results-report]
```

**How it runs.** `hci_dag.py` builds the sub-plan with `planner.hci_dag_plan(...)`, validates it
with the same validator and runs it with the same executor as any composed plan, so audit,
benchmark and fallback behaviour are identical. The outer plan shows one node; the step records
of the inner DAG are kept in the report.

**When the agent uses it.** Only when the user asks for it explicitly ("run the Geti HCI
pipeline", "full HCI DAG"). Otherwise the planner composes the individual skills, which
allows subsets (e.g. detect + count only) and custom choices.

**Parameters.** `channel_mapping`, `tile_size` (640), `detection_backend`,
`segmentation_backend` (auto | microsam | otsu), `classification_backend`
(auto | resnet | markers | morphology), `measure`.

**Why it matters.** It is the "art of the possible" demo for Geti: once the Geti-trained
detector, SAM and ResNet IRs are exported and their paths are set in `models.yaml`, the same
DAG runs on them (detector: config only; SAM / ResNet: plus a thin I/O adapter if their export
layout differs). Until then, open-source models stand in (section 5).

## 5. Open-source model pipeline (stand-ins for the Geti models)

| Step | Ticket | Open model | Licence | Conversion | Validation |
|---|---|---|---|---|---|
| Detection | 96794 | RF-DETR base (COCO) | Apache-2.0 | existing IR | wiring / latency only (COCO classes are not cells) |
| Segmentation | 96797 | micro-sam `vit_b_lm` (Archit et al., Nat. Methods 2025) | CC BY 4.0 | `tools/convert_microsam.py`: encoder IR (FP16) + box-prompt decoder IR | mask IoU 0.97 / 0.94 vs the published reference masks |
| Classification | 96798 | ResNet-18 trained on MedMNIST BloodMNIST (8 blood-cell types) | weights ours, data CC BY 4.0 | `tools/train_resnet_bloodmnist.py` (CPU, ~15 min) | BloodMNIST test 98.0 %; on boxes found by the pipeline itself (detect -> micro-sam -> crop) 90 % (48 cells, 8 classes) |

Prompts that select them: "segment with SAM / micro-sam / segment anything" ->
`segmentation_backend=microsam`; "ResNet", "BloodMNIST", "blood smear", "white blood cells",
"leukocytes" -> `classification_backend=resnet`. Both stay opt-in (`auto: false`), so
fluorescence and tissue requests keep their current behaviour.

What we learned on real data (honest numbers for the Geti discussion):

* **The model is only as good as its training domain.** On BloodMNIST-style images the full
  open pipeline classifies 90 % of cells correctly. On a different lab's smears (BCCD, other
  microscope and stain) white cells land in white-cell classes but red cells come out as
  "platelet" because BloodMNIST has no red-cell class. This is exactly the gap a Geti model
  trained on the customer's own images closes.
* **Crop framing matters.** The first ResNet (98.7 % on the dataset) dropped to 54 % on
  detector boxes; retraining with zoom / shift / stain augmentation brought it to 90 %.
* **The classical detector fragments blood smears** (about 150 objects, white cells missed),
  so segmentation and classification inherit its errors. A domain-trained detector
  (Geti RF-DETR) is the first model to ask for.
* **Speed (CPU, 16 threads):** micro-sam about 6 s per 1024 px window (150 boxes), ResNet
  about 0.2 s for 150 cells, whole run about 7 s for a 640 x 480 smear.

## 6. Where to look in the code

| Concern | File |
|---|---|
| Intent rules, composition, HCI DAG plan | `src/microscopy_agent/planner.py` |
| Intent / plan data model | `src/microscopy_agent/plan.py` |
| Validator + repair | `src/microscopy_agent/validator.py` |
| Executor (retry, fallback, artifacts) | `src/microscopy_agent/executor.py` |
| ADK workflow (understand -> plan -> HITL -> run -> narrate) | `src/microscopy_agent/workflow.py` |
| Guardrails | `src/microscopy_agent/guardrails.py` |
| Model registry (`models.yaml` -> OpenVINO) | `src/microscopy_agent/models.py` |
| Skill registry (contracts) | `src/microscopy_agent/registry.py` |
| Memory (templates, saved workflows) | `src/microscopy_agent/memory.py` |
