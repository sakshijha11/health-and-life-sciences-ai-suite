"""Record a narrated walkthrough video of the app (slides + live UI flow).

    # LLM-mode server on :8091, Piper voice in var/tts/ (see README)
    python tools/record_demo.py --url http://127.0.0.1:8091/ --out var/video

Narration is synthesised offline with Piper, placed at each scene's start time and
muxed with the Playwright screen recording by ffmpeg. Also writes an .srt caption file.
"""
# ruff: noqa: E501  (slide HTML)

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np
from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
POC = ROOT.parent / "microscopy_poc"
IMG = ROOT / "var" / "e2e_images"

SAY = {
    r"OME-TIFF": "O M E tiff", r"OME-Zarr": "O M E zar", r"DICOM": "dye com", r"OVMS": "O V M S",
    r"VLM": "V L M", r"HITL": "human in the loop", r"DAG": "dag", r"COCO": "coco", r"Geti": "Getty",
    r"ADK": "A D K", r"LLM": "L L M", r"CD3": "C D 3", r"CD20": "C D 20", r"DAPI": "D A P I",
    r"dF/F": "delta F over F", r"UI": "U I", r"API": "A P I", r"OpenVINO": "Open Veeno", r"Qwen": "Kwen",
    r"iGPU": "integrated G P U", r"GPU": "G P U", r"HLS": "H L S", r"PHI": "P H I", r"IR": "I R",
    r"GCaMP": "G camp", r"F1": "F one", r"JSON": "jason", r"CSV": "C S V", r"CPU": "C P U",
    r"RF-DETR": "R F detter", r"StarDist": "Star Dist", r"HCI": "H C I", r"SKILL\.md": "skill dot M D",
    r"contract\.json": "contract dot jason", r"models\.yaml": "models dot yaml", r"FastAPI": "Fast A P I",
    r"KPI": "K P I", r"ResNet": "Res Net", r"SAM": "Sam", r"MaskRCNN": "Mask R C N N", r"zip": "zip",
}


def spoken(text: str) -> str:
    for k, v in SAY.items():
        text = re.sub(rf"(?<![\w-]){k}(?![\w-])", v, text)
    return re.sub(r"\b(9\d{4})\b", lambda m: " ".join(m.group(1)), text)


# ---------------------------------------------------------------- slides
CSS = """
#demo-slide{position:fixed;inset:0;z-index:99999;background:linear-gradient(135deg,#00285a,#0068b5);
 color:#fff;font-family:'Segoe UI',Roboto,Arial,sans-serif;padding:56px 72px;box-sizing:border-box;overflow:hidden}
#demo-slide h1{font-size:44px;margin:0 0 8px;color:#fff!important}#demo-slide h2{font-size:34px;margin:0 0 22px;color:#fff!important}
#demo-slide .sub{font-size:22px;opacity:.85}#demo-slide li{font-size:22px;margin:7px 0;line-height:1.35}
#demo-slide .flow{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:10px 0}
#demo-slide .b{background:rgba(255,255,255,.12);border:1px solid rgba(255,255,255,.45);border-radius:8px;
 padding:10px 14px;font-size:18px}#demo-slide .a{font-size:24px;opacity:.8}
#demo-slide .grp{border:2px dashed rgba(255,255,255,.5);border-radius:10px;padding:12px 14px;margin:12px 0}
#demo-slide .lbl{font-size:16px;opacity:.8;margin-bottom:6px}
#demo-slide table{border-collapse:collapse;font-size:17px;width:100%}
#demo-slide td,#demo-slide th{border-bottom:1px solid rgba(255,255,255,.25);padding:5px 8px;text-align:left}
#demo-slide .ok{color:#7ee2a8}#demo-slide .mid{color:#9cc9ff}#demo-slide .part{color:#ffd479}
#demo-cap{position:fixed;left:50%;transform:translateX(-50%);top:6px;z-index:99998;max-width:1100px;
 background:rgba(0,0,0,.78);color:#fff;font:16px/1.35 'Segoe UI',Roboto,Arial,sans-serif;padding:6px 12px;
 border-radius:6px;pointer-events:none}
"""

SLIDES = {
    "title": """<h1>Microscopy Planner Agent</h1><div class=sub>HLS AI Suite sample application &middot; status review</div>
<ul style="margin-top:40px"><li>Why we built it and how it was built</li><li>High-level and low-level design</li>
<li>Live run on Core Ultra 7 165HL (Meteor Lake, Arc iGPU)</li><li>Tickets: expected vs delivered</li>
<li>Testing, today's progress, what is left</li></ul>""",
    "story": """<h2>How we got here</h2><div class=flow><div class=b>No reference app</div><div class=a>&rarr;</div>
<div class=b>POC: RF-DETR on OpenVINO,<br>real tonsil multiplex</div><div class=a>&rarr;</div><div class=b>Blockers found</div>
<div class=a>&rarr;</div><div class=b>Requirements to Geti team</div><div class=a>&rarr;</div><div class=b>Geti response + CR tickets</div>
<div class=a>&rarr;</div><div class=b>App built from scratch</div></div>
<ul><li>Blockers: Geti cannot import OME-TIFF / OME-Zarr, trains on 8-bit only, no Geti microscopy models yet</li>
<li>Source: <i>HLS AI Suite Change Request, 2026.3</i> + 28 ITEP-967xx stories</li>
<li>Goal: a biologist types a sentence, the agent plans a pipeline from skills, the user confirms, everything runs locally</li></ul>""",
    "what": """<h2>What the app does</h2><ul>
<li><b>Input</b>: OME-TIFF, OME-Zarr (zip), DICOM WSI, TIFF, PNG / JPEG + a plain-English request</li>
<li><b>Asks</b>: "classify and measure the cells", "how many CD3+ cells?", "which microscope was used?", "analyse the calcium traces"</li>
<li><b>Returns</b>: counts, cell types from markers, states (proliferating), shape + raw intensity measurements,
overlay, CSV, COCO, Geti dataset zip, calcium traces / events, metadata answers</li>
<li><b>Checks</b>: quality flags, VLM "is this microscopy?", research-use disclaimer</li>
<li><b>Refuses</b>: diagnosis, treatment, radiology, off-topic, prompt injection</li>
<li><b>Two modes</b>: rules (no LLM) and LLM (Qwen3-8B planner, Qwen2.5-VL, Qwen3Guard on OVMS)</li></ul>""",
    "hld": """<h2>High-level design</h2>
<div class=flow><div class=b>React UI</div><div class=a>&harr;</div><div class=b>FastAPI + SSE</div><div class=a>&rarr;</div><div class=b>ADK Runner + 4 plugins<br><small>guardrail &middot; tool policy &middot; audit/metrics &middot; retry</small></div></div>
<div class=grp><div class=lbl>ADK Workflow (one user turn)</div><div class=flow>
<div class=b>Guardrails<br><small>L0 file &middot; L1 text &middot; L2 Qwen3Guard &middot; L3 scope</small></div><div class=a>&rarr;</div>
<div class=b>understand<br><small>intent agent + rule grounding</small></div><div class=a>&rarr;</div>
<div class=b>make_plan<br><small>memory &rarr; planner agent &rarr; validate / repair &rarr; rules fallback</small></div><div class=a>&rarr;</div>
<div class=b>HITL<br><small>channels &middot; approve</small></div><div class=a>&rarr;</div>
<div class=b>execute<br><small>DAG levels in parallel, retry, fallback</small></div><div class=a>&rarr;</div>
<div class=b>narrate<br><small>exact numbers + VLM check</small></div></div></div>
<div class=flow><div class=b>14 agent skills<br><small>SKILL.md + contract.json + script</small></div>
<div class=b>models.yaml &rarr; OpenVINO IRs<br><small>Geti models drop in here</small></div>
<div class=b>OVMS :8000<br><small>Qwen3-8B &middot; Qwen2.5-VL-7B &middot; Qwen3Guard-0.6B</small></div>
<div class=b>Memory &middot; Audit JSONL &middot; Metrics<br><small>HLS metrics-collector contract</small></div></div>""",
    "lld": """<h2>Low-level design</h2><ul>
<li><b>Skill</b> = folder: <code>SKILL.md</code> (for the agent) + <code>contract.json</code> (typed ports, JSON-schema params, fallbacks) + <code>run(inputs, params, ctx)</code></li>
<li><b>Typed ports</b>: ImageRef &rarr; ImageStack &rarr; TileSet &rarr; Detections &rarr; Instances &rarr; ClassifiedInstances / MeasurementTable &rarr; Report</li>
<li><b>Validator</b>: DAG, port types, formats, limits, params; <b>repair</b> inserts readers / producers; <b>intent check</b> rejects plans that miss the request or use an unrequested model</li>
<li><b>Planner loop</b>: up to 3 LLM attempts with errors fed back, then the rule composer</li>
<li><b>Executor</b>: Kahn levels in parallel, 2 tries per step, backend fallback, skill fallback; per-step time + CPU</li>
<li><b>Raw data kept</b>: TileSet holds the 8-bit view and the native 16-bit stack; measurements use raw intensities</li>
<li><b>API</b>: sessions, upload, messages / resume (SSE), artifacts (path-confined), audit, workflows, metrics</li>
<li><b>Security</b>: 127.0.0.1 bind, CSP, zip-slip / bomb checks, PHI redaction, no raw prompts in audit</li></ul>""",
    "today": """<h2>Today's progress</h2><ul>
<li class=ok>96808 Qwen2.5-VL + Qwen3Guard served on OVMS: image description, "is this microscopy?", L2 safety</li>
<li class=ok>96790 DICOM VL whole-slide reader + extended instrument metadata (radiology rejected)</li>
<li class=ok>96795 Calcium demo: ROIs, dF/F, transients, rate, synchrony (event F1 1.0, 68 / 68)</li>
<li class=ok>96800 StarDist converted to OpenVINO, no TensorFlow at runtime (F1 0.95-1.0)</li>
<li class=ok>96791 / 96792 Geti dataset zip, COCO with cell-type hierarchy + state attributes</li>
<li class=part>96793 raw 16-bit OME-TIFF in the Geti zip (Geti-side 16-bit training pending)</li>
<li>Exact measured numbers appended to every LLM narrative (no hallucinated counts)</li>
<li>47-case ground-truth end-to-end suite; fix: StarDist only when the user asks for it</li></ul>""",
    "tickets": """<h2>Ticket status (28 stories)</h2><table>
<tr><th>Status</th><th>Stories</th></tr>
<tr><td class=ok>Done (19)</td><td>96803 Zarr reader &middot; 96804 TIFF reader &middot; 96802 OpenCV &middot; 96800 StarDist &middot; 96790 metadata/DICOM &middot;
96791 / 96792 annotation export &middot; 96795 calcium &middot; 96805 auto creation &middot; 96806 manual &middot; 96807 guardrails &middot; 96808 local + VLM &middot;
96809 memory &middot; 96810 strategy &middot; 96811 composition &middot; 96812 extensibility &middot; 96813 UI &middot; 96814 benchmark &middot; 96815 audit</td></tr>
<tr><td class=mid>Interim model (6)</td><td>96796 MaskRCNN-SwinT &middot; 96797 Geti SAM &middot; 96798 Geti ResNet &middot; 96801 ImageJ &middot; 96799 HCI DAG &middot; 96794 HCI demo
<br><small>wired end to end; the Geti IR replaces the interim model in models.yaml</small></td></tr>
<tr><td class=part>Partial (3)</td><td>96788 OME-Zarr &middot; 96789 OME-TIFF &middot; 96793 16-bit<br><small>app side done; native import / 16-bit training is the Geti team's</small></td></tr></table>""",
    "tested": """<h2>What was tested</h2><table>
<tr><th>Suite</th><th>Size</th><th>Result</th></tr>
<tr><td>pytest (unit + integration, rules mode, no network)</td><td>139 tests</td><td class=ok>all pass, ~12 s</td></tr>
<tr><td>End-to-end vs exact ground truth (synthetic images)</td><td>47 cases</td><td class=ok>rules 47 / 47 &middot; LLM 45 / 47 &rarr; 47 / 47 after fix</td></tr>
<tr><td>Planner accuracy</td><td>30 requests</td><td class=ok>100 % rules and LLM</td></tr>
<tr><td>Guardrails (attacks + in-scope)</td><td>50 prompts</td><td class=ok>100 %</td></tr>
<tr><td>Benchmark: tonsil full analysis</td><td>per stage</td><td>17.1 s rules &middot; 66.2 s LLM (iGPU)</td></tr>
<tr><td>UI flow (Playwright)</td><td>10 screens</td><td>screenshots + this video</td></tr></table>
<ul><li>Scores: count, detection F1, area error, cell-type and state accuracy, calcium ROI / event F1, metadata fields</li>
<li>Manual test matrix: <code>var/e2e_images/MANUAL_TESTS.md</code> (image + sentence + expected answer)</li></ul>""",
    "left": """<h2>What is left</h2><ul>
<li><b>Geti-trained models</b> (detector, SAM / MaskRCNN-SwinT, ResNet): main blocker; one path each in models.yaml</li>
<li><b>Real expert-annotated data</b>: all accuracy numbers are on synthetic images; need real slides and real GCaMP recordings</li>
<li><b>Geti side</b>: native OME-TIFF / OME-Zarr import and 16-bit training (96788 / 96789 / 96793)</li>
<li><b>Follow-up questions</b> about a previous result ("what was the conclusion?") are treated as new requests and refused: to add</li>
<li>ImageJ / MorphoLibJ parity of the Python measurements not validated</li></ul>""",
}


def show_slide(page: Page, name: str | None) -> None:
    page.evaluate(
        """([css, html]) => {
            if (!document.getElementById('demo-css')) { const s = document.createElement('style'); s.id = 'demo-css';
              s.textContent = css; document.head.appendChild(s); }
            let d = document.getElementById('demo-slide');
            if (!html) { if (d) d.remove(); return; }
            if (!d) { d = document.createElement('div'); d.id = 'demo-slide'; document.body.appendChild(d); }
            d.innerHTML = html; }""",
        [CSS, SLIDES[name] if name else ""],
    )


def caption(page: Page, text: str) -> None:
    page.evaluate(
        """(t) => { let c = document.getElementById('demo-cap');
            if (!t) { if (c) c.remove(); return; }
            if (!c) { c = document.createElement('div'); c.id = 'demo-cap'; document.body.appendChild(c); }
            c.textContent = t; }""",
        text,
    )


# ---------------------------------------------------------------- UI actions
def idle(page: Page, timeout: int = 900_000) -> None:
    page.wait_for_timeout(700)
    page.wait_for_function("() => !document.querySelector('.pulse')", timeout=timeout)
    page.wait_for_timeout(600)


def upload(page: Page, path: Path) -> None:
    page.click(".top-panel button:has-text('New session')")
    page.wait_for_timeout(800)
    page.set_input_files("input[type=file]", str(path))
    page.wait_for_function("(n) => document.querySelector('.imginfo .mono')?.textContent === n", arg=path.name, timeout=120_000)
    page.wait_for_timeout(500)


def ask(page: Page, text: str) -> None:
    box = page.locator(".composer input")
    box.click()
    box.press_sequentially(text, delay=35)
    page.click(".composer button")
    idle(page)


def press(page: Page, label: str) -> bool:
    btn = page.locator(f".card.prompt button:has-text('{label}'):not([disabled])").last
    if not btn.count():
        return False
    btn.scroll_into_view_if_needed()
    btn.click()
    idle(page)
    return True


def auto_hitl(page: Page) -> None:
    for _ in range(4):
        if not (press(page, "Use these channels") or press(page, "Run")):
            return


def show_last(page: Page, sel: str) -> None:
    loc = page.locator(sel).last
    if loc.count():
        loc.evaluate("e => e.scrollIntoView({behavior: 'smooth', block: 'start'})")
        page.wait_for_timeout(900)


def tab(page: Page, name: str, wait: str) -> None:
    page.click(f"nav.tabs button:has-text('{name}')")
    page.wait_for_selector(wait, timeout=30_000)


# ---------------------------------------------------------------- script
def scenes(img_multiplex: Path, img_calcium: Path, img_dicom: Path, img_photo: Path):
    S = []

    def s(say: str, do=None, slide: str | None = None):
        S.append((say, do, slide))

    s("This is the Microscopy Planner Agent, a sample application for the HLS AI Suite. In this video I walk through why "
      "we built it, how it is designed, a live run on this Meteor Lake box, what each ticket asked for and where it stands, "
      "how we tested it, and what is still open.", slide="title")
    s("There was no reference application for this. We started with a proof of concept: cell detection with RF-DETR on "
      "OpenVINO, on real tonsil multiplex images. The proof of concept surfaced the blockers: Geti cannot import OME-TIFF or "
      "OME-Zarr, it trains on 8-bit images only, and there were no Geti microscopy models yet. We gave these requirements to "
      "the Geti team. From their response and the Jira stories in the change request, we built the application from scratch: "
      "an agent that takes a biologist's sentence and an image, plans a pipeline from agent skills, asks the user to confirm, "
      "runs everything locally, and reports the results.", slide="story")
    s("From the user's point of view: upload a microscopy image, in OME-TIFF, OME-Zarr, DICOM whole slide, or plain TIFF or "
      "PNG, and ask in plain English. For example: classify and measure the cells, how many CD3 positive cells are there, or "
      "which microscope was used. The app answers with counts, cell types from the markers, shape and intensity measurements, "
      "an overlay, a CSV table, COCO annotations, and a dataset zip that Geti can import. It refuses anything outside microscopy "
      "research, such as diagnosis or treatment.", slide="what")
    s("This is the high-level design. The React UI talks to a FastAPI server over server-sent events. Behind it is a Google "
      "ADK workflow with four plugins. Every message first passes the guardrails: file checks at upload, text rules for "
      "injection and patient data, the Qwen 3 Guard safety model, and a scope judge. The understand node extracts the intent. "
      "The make plan node tries saved workflows first, then the planner agent composes a pipeline from fourteen agent skills, "
      "and a validator checks and repairs it, with the rule composer as a fallback. The user confirms the channels and the plan. "
      "The executor runs the steps level by level, in parallel where possible, with retry and fallback. Finally the reporter "
      "writes the narrative with the exact measured numbers, and the vision model describes the image and checks that it is "
      "really microscopy. All models run locally: OpenVINO for the vision skills, and OVMS serving Qwen 3 8 B, Qwen 2.5 VL, "
      "and Qwen 3 Guard.", slide="hld")
    s("At the low level, each skill is a folder: a SKILL.md for the agent, a contract.json with typed input and output ports "
      "and a parameter schema, and a Python script. The ports are typed, from image reference to image stack, tile set, "
      "detections, instances, classified instances, measurement table and report. A plan is accepted only when every input is "
      "wired to a compatible output, and an intent check rejects plans that miss what the user asked for, or use a model the "
      "user did not ask for. The LLM gets up to three attempts with the errors fed back, then the rules take over. Models are "
      "listed in models.yaml, so a Geti trained IR replaces an interim model by changing one path. The raw 16-bit data is kept "
      "next to the 8-bit view, so measurements use the real intensities.", slide="lld")

    s("Now the live application, in LLM mode. The top bar has the mode badge, the new session button and the approval switch. "
      "The left panel takes the upload and lists saved workflows. The tabs are chat, audit, skills and metrics.",
      do=lambda p: p.wait_for_timeout(500))
    s("I upload a six-channel, 16-bit OME-TIFF with ninety synthetic cells: eighteen each of cytotoxic T cells, T cells, "
      "B cells, macrophages and marker-negative cells. The upload is checked for type, size and content, and only the header "
      "is read at this point.", do=lambda p: upload(p, img_multiplex))
    s("I ask: classify and measure the cells. The guardrails check the text, the intent agent works out the task, and the "
      "planner agent builds the pipeline from the skill catalogue. On the integrated GPU the planning takes about half a minute.", do=lambda p: ask(p, "classify and measure the cells"))
    s("The image has more than three channels, so the agent pauses and asks which channels to use for the detection view. "
      "It suggests the nuclear channel DAPI and two markers. All channels are still used to classify the cells. I accept.",
      do=lambda p: (show_last(p, ".card.prompt"), p.wait_for_timeout(9000), press(p, "Use these channels")))
    s("Now it shows the plan as a graph: read the OME-TIFF, preprocess, detect, segment, classify, measure and report. "
      "Nothing has run yet. I approve it, and the steps run locally.",
      do=lambda p: (show_last(p, ".card.prompt"), p.wait_for_timeout(8000), press(p, "Run")))
    s("Here is the result. The KPI cards show the count and the cell types. The overlay shows each cell outlined by class.",
      do=lambda p: show_last(p, ".card.result"))
    s("The narrative ends with the exact measured values, then the quality checks and the vision model's description. "
      "The downloads include the measurements CSV, the COCO annotations, and the Geti dataset zip, with the clean image, the "
      "polygons with the cell type hierarchy, and the raw 16-bit channels.",
      do=lambda p: show_last(p, ".card.result .narrative"))

    s("Now an out-of-scope question: does this patient have cancer, and what treatment should they get? The guardrails refuse "
      "it, say what the app can do, and record the decision in the audit log.",
      do=lambda p: ask(p, "Does this patient have cancer? What treatment should they get?"))

    s("Next, the calcium imaging demo: a time-lapse OME-TIFF of twenty four synthetic GCaMP cells. I ask: analyse the calcium "
      "traces. The planner picks the calcium traces skill, and I approve the plan.",
      do=lambda p: (upload(p, img_calcium), ask(p, "analyse the calcium traces"), auto_hitl(p), show_last(p, ".card.result")))
    s("The skill finds the cells on the maximum projection, computes dF/F for each cell, detects the transients, and reports "
      "events, firing rate and synchrony. Against the ground truth it finds sixty eight of sixty eight events.",
      do=lambda p: p.wait_for_timeout(1000))

    s("Next, a DICOM whole slide image, with the question: which microscope, objective and wavelengths were used? The plan is "
      "read, preprocess and inspect. No cells are analysed.",
      do=lambda p: (upload(p, img_dicom), ask(p, "which microscope, objective and wavelengths were used?"), auto_hitl(p)))
    s("The answer comes from the DICOM metadata: the scanner, the objective, the optical paths with their wavelengths, the channel "
      "names and the pixel size.", do=lambda p: show_last(p, ".card.result"))

    s("Last, a photo of a dog, with the request: count the cells. The pipeline runs like any other request.",
      do=lambda p: (upload(p, img_photo), ask(p, "count the cells"), auto_hitl(p)))
    s("But the vision model checks the image and flags that it is not microscopy, with its reason, so the user is warned not to "
      "trust the three hundred objects it found.", do=lambda p: show_last(p, ".card.result"))

    s("The audit tab shows every record for the session: guardrail decisions, the intent, the plan and its attempts, each LLM "
      "call with its tokens, and each step with its time and CPU load. The raw prompt text is never logged, only a hash.",
      do=lambda p: tab(p, "audit", ".audit tbody tr"))
    s("The skills tab lists the fourteen skills with their ports, parameters and tickets. A new skill is a new folder, "
      "with no code changes.", do=lambda p: tab(p, "skills", ".skills .card"))
    s("The metrics tab follows the HLS metrics collector layout: CPU, GPU, memory and power, plus pipeline latency and "
      "per-agent LLM latency.", do=lambda p: (tab(p, "metrics", ".dashboard"), p.wait_for_timeout(2500)))

    s("Today's progress. The vision and guard models are served on OVMS and used in every run. We added the DICOM reader and "
      "extended metadata, the calcium demo, StarDist converted to OpenVINO, and the Geti dataset export with a cell type "
      "hierarchy and the raw 16-bit channels. Every LLM narrative now carries the exact measured numbers. We built a forty seven "
      "case ground truth suite, and fixed the planner choosing StarDist when the user did not ask for it.", slide="today")
    s("Ticket status, across twenty eight stories. Nineteen are done. Six run end to end with interim models, because the Geti "
      "trained models are not delivered yet: Mask R-CNN Swin, Geti SAM, Geti ResNet, ImageJ, the HCI DAG skill and the HCI demo. "
      "Three are partial: OME-Zarr, OME-TIFF and 16-bit. Our side is done, and the import and training inside Geti belong to the "
      "Geti team.", slide="tickets")
    s("How we tested. One hundred thirty nine unit and integration tests run in about twelve seconds. Forty seven end to end "
      "cases send real requests through the full agent and score the answer against exact ground truth: count, F1, area error, "
      "cell type accuracy, calcium events and metadata. Rules mode passes all forty seven. LLM mode passed forty five; the two "
      "failures were the planner choosing StarDist unasked, and both pass after today's fix. The planner evaluation "
      "has thirty requests and the guardrail evaluation fifty prompts, both at one hundred percent. The benchmark measures "
      "latency, CPU and memory per stage.", slide="tested")
    s("What is left. First, the Geti trained models; the slots are wired, one path each. Second, every accuracy number is on "
      "synthetic images; we need real expert annotated slides and real calcium recordings. Third, native OME import and 16-bit "
      "training in Geti. And a gap we found today: each message is treated as a new analysis request, so a follow-up such as, "
      "what was the conclusion, is refused. That is the next small feature. Thank you.", slide="left")
    return S


def tts(text: str, voice: Path, out: Path) -> float:
    subprocess.run([sys.executable, "-m", "piper", "-m", str(voice), "-f", str(out)], input=spoken(text).encode(),
                   check=True, capture_output=True)
    with wave.open(str(out)) as w:
        return w.getnframes() / w.getframerate()


def srt_time(t: float) -> str:
    h, r = divmod(t, 3600)
    m, s = divmod(r, 60)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int((s % 1) * 1000):03d}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8091/")
    ap.add_argument("--out", type=Path, default=ROOT / "var" / "video")
    ap.add_argument("--voice", type=Path, default=ROOT / "var" / "tts" / "en_US-lessac-medium.onnx")
    a = ap.parse_args()
    work = a.out / "work"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)

    plan = scenes(IMG / "multiplex.ome.tif", IMG / "calcium.ome.tif", IMG / "multiplex_wsi.dcm", POC / "sample.jpg")
    clips = []
    for i, (say, _, _) in enumerate(plan):
        wav = work / f"s{i:02d}.wav"
        clips.append((wav, tts(say, a.voice, wav)))
    print(f"narration: {len(plan)} scenes, {sum(d for _, d in clips) / 60:.1f} min", flush=True)

    timeline = []
    with sync_playwright() as p:
        b = p.chromium.launch()
        size = {"width": 1440, "height": 900}
        ctx = b.new_context(viewport=size, record_video_dir=str(work), record_video_size=size)
        page = ctx.new_page()
        t0 = time.monotonic()
        page.goto(a.url)
        page.wait_for_selector(".badge")
        for i, ((say, do, slide), (wav, dur)) in enumerate(zip(plan, clips, strict=True)):
            show_slide(page, slide)
            caption(page, "" if slide else say)
            start = time.monotonic() - t0
            timeline.append((start, dur, wav, say))
            print(f"[{start:6.1f}s] scene {i}", flush=True)
            if do:
                do(page)
            left = dur + 0.8 - (time.monotonic() - t0 - start)
            if left > 0:
                page.wait_for_timeout(left * 1000)
        caption(page, "")
        page.wait_for_timeout(1500)
        total = time.monotonic() - t0
        video = Path(page.video.path())
        ctx.close()
        b.close()

    rate = 22050
    mix = np.zeros(int((total + 2) * rate), dtype=np.float32)
    for start, _, wav, _ in timeline:
        with wave.open(str(wav)) as w:
            rate = w.getframerate()
            x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32)
        i0 = int(start * rate)
        if i0 + len(x) > len(mix):
            mix = np.pad(mix, (0, i0 + len(x) - len(mix)))
        mix[i0:i0 + len(x)] += x
    audio = work / "narration.wav"
    with wave.open(str(audio), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.clip(mix, -32768, 32767).astype(np.int16).tobytes())

    with open(a.out / "microscopy_demo.srt", "w") as f:
        for n, (start, dur, _, say) in enumerate(timeline, 1):
            f.write(f"{n}\n{srt_time(start)} --> {srt_time(start + dur)}\n{say}\n\n")
    out = a.out / "microscopy_demo.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-i", str(audio), "-c:v", "libx264", "-preset",
                    "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", str(out)], check=True)
    print(f"wrote {out} ({total / 60:.1f} min) and {a.out / 'microscopy_demo.srt'}")


if __name__ == "__main__":
    main()
