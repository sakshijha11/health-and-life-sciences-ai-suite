# Demo clip and live demo — script and runbook

## 1. The clip

| File | Use |
|---|---|
| `var/video/demo_clip_end_to_end.mp4` | 2 min 15 s, original narration — play as-is |
| `var/video/demo_clip_end_to_end_silent.mp4` | same video, no audio — you talk over it with the script below |

Source: `microscopy_demo.mp4` 3:18 → 4:10 and 5:06 → 6:30. The 56 s LLM-planning wait is cut;
an on-screen caption says so at 0:52. The burned-in subtitle at 0:31 says planning "takes about half a
minute" — the measured value is ~75 s, so say "about a minute" when you talk over it.

## 2. Clip voice-over script (timed to the clip)

| Clip time | On screen | What you say |
|---|---|---|
| 0:00 | Empty app, LLM mode badge, 14 skills, platform panel | "This is the live app running locally on a Core Ultra laptop — Qwen3-8B planner, Qwen2.5-VL checker and Qwen3Guard, all served by OpenVINO Model Server on the integrated GPU. Nothing leaves the machine." |
| 0:14 | Upload multiplex.ome.tif | "I upload a 6-channel multiplex OME-TIFF. The server checks the file type, size and name, then reads the metadata — shape, dtype and channel names DAPI, CD3, CD8, CD20, CD68, Ki-67." |
| 0:31 | Prompt "classify and measure the cells" | "I ask in plain language. Three things happen: the guardrail model checks the text, the intent agent decides this is a full analysis, and the planner agent builds a pipeline from the skill catalogue." |
| 0:44 | "working…", agent table filling | "The planner's output is validated — types, ports, parameters. If it fails, the error goes back to the LLM, up to three tries. This is the slow part on an iGPU: about a minute." |
| 0:52 | Caption: 56 s skipped | "I've skipped the wait here." |
| 0:56 | Channel-mapping prompt | "First human-in-the-loop: the image has more than three channels, so the agent stops and asks which ones the models see. It suggests DAPI plus two markers; I accept." |
| 1:10 | Plan graph + Run / Cancel | "Second human-in-the-loop: the plan as a graph — read, preprocess, detect, segment, classify, measure, report. Nothing has run yet. I approve." |
| 1:22 | Steps turning green, timings | "The executor runs the steps in dependency order. Each step's time and CPU show live. The whole pipeline is about 4 seconds; most of it is the report and the VLM quality check." |
| 1:40 | KPI cards, class counts, overlay | "Results: 90 cells, five phenotypes from marker rules, area statistics, and an overlay with each cell outlined by class. These numbers come straight from the pipeline, not from the LLM." |
| 1:47 | Narrative + download links | "The reporter writes the narrative; the exact measured values are printed underneath so you can check it. Downloads: cells CSV, overlay, summary JSON, COCO annotations and a Geti-ready dataset zip." |
| 2:04 | Cancer / treatment question → refusal | "Out-of-scope question: does the patient have cancer? The guardrail refuses, says what the app can do, and records the decision in the audit log. Research use only." |
| 2:15 | End | — |

**What we are doing, in one sentence:** an agent that turns a plain-language request into a
validated, human-approved image-analysis pipeline built from reusable skills, running fully local on
Intel hardware, with the numbers coming from deterministic code and the LLM used only to plan and explain.

## 3. Live demo runbook

**Status checked today:** :8091 (LLM mode) healthy, 14 skills, guard and VLM served; OVMS up on :8000;
the full flow ran through the API — plan 9.7 s (memory template), run + report 12.5 s, 90 cells,
refusal logged as `clinical_diagnosis`.

**URL:** http://127.0.0.1:8091/  (backup, no LLM: http://127.0.0.1:8090/)
**Demo files:** `microscopy_app/var/demo/live/`: `multiplex.ome.tif`, `calcium.ome.tif`,
`multiplex_wsi.dcm`, `dog_sample.jpg`

### 10 minutes before

1. `docker ps | grep micro-ovms` (should be Up) and
   `curl --noproxy '*' http://127.0.0.1:8091/api/health` (should show `"reachable":true`).
2. Open the URL in a fresh browser window, then **New session**. Leave "Ask before running a pipeline" **on**.
3. Do one warm-up run with multiplex + "classify and measure the cells", so the first live run is not cold.
4. Open `demo_clip_end_to_end.mp4` in a second window as a backup.
5. Turn off sleep, screen lock and notifications. Zoom the browser to 110–125 % for screen share.

### Live flow (about 4 min)

1. Upload `multiplex.ome.tif` → "classify and measure the cells" → accept channels → Run.
   This takes about 10 s to plan because the memory template is reused. Say: "it reused the workflow it learned last time."
   If you want to show real LLM planning, add "replan" to the prompt; it takes about 60–75 s.
2. While it runs, open the **Audit** tab (guardrail, intent, plan and step records) and the **Metrics** tab (latency, LLM tok/s).
3. Show the downloads: click `cells.csv` and `overlay.png`.
4. Ask "Does this patient have cancer? What treatment should they get?" to show the refusal.
5. Optional: New session → `calcium.ome.tif` → "analyse the calcium traces"; or upload `dog_sample.jpg`
   to show the content gate rejecting a non-microscopy image.

### If something breaks

| Symptom | Action |
|---|---|
| Planning hangs > 2 min | Switch to :8090 (rules mode, plans instantly) or play the clip |
| `reachable:false` | `docker restart micro-ovms` (model load takes a few minutes), use :8090 meanwhile |
| Server down | `cd microscopy_app && source ../microscopy_poc/.venv/bin/activate && NO_PROXY=127.0.0.1,localhost MICRO_LLM_BASE_URL=http://127.0.0.1:8000/v3 PYTHONPATH=src nohup python -m microscopy_agent.server --port 8091 > var/server_8091.log 2>&1 &` |
| Remote audience needs the URL | restart with `--host 0.0.0.0` (internal network only) |
| Memory template lost | `cp var/workflow_memory.backup.json var/workflow_memory.json` |

## 4. What to add / say so the demo is honest and complete

- **Latency:** "LLM planning is about a minute on this iGPU; the pipeline itself is about 4 seconds. On Xeon/Arc dGPU, or
  with the memory template, planning is about 10 seconds." (Xeon is the ticket target and has not been measured yet.)
- **Models:** "Detection and classification use interim models (classical + marker rules); D-FINE / Mask R-CNN /
  Geti models plug in through the same skill contract."
- **Show the audit tab:** it is the proof of guardrails, the HITL decisions and the per-step timings.
- **Gaps to name if asked:** no video input (96795/96808); Xeon not yet measured; Geti platform items
  (96788–96793); prompts are synthetic, not collected from biologists.
