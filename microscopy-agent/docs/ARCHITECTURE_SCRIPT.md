# Architecture talk script: HLD, LLD and decisions

Speaker script for the two diagrams. About 12 minutes in total: 4 for the HLD, 6 for the LLD, and 2 for the decisions.
Images: [images/hld.png](images/hld.png) and [images/lld.png](images/lld.png). The editable sources are the `.svg` files next to them.
All numbers come from the real run in audit session `8b14ceb7` (multiplex.ome.tif, "classify and measure the cells", LLM mode).

How to use it: say the indented lines out loud. `[point]` tells you where to point on the image.

---

## Part 1: HLD (about 4 min)

![HLD](images/hld.png)

**1. Opening** `[point: title]`
> This is the Microscopy Planner Agent, a sample application for the HLS AI Suite. A researcher uploads a microscopy image and asks in plain English. The agent plans an analysis pipeline, the user confirms it, and it runs completely on this device. No cloud, and nothing leaves the box.

**2. Client** `[point: Researcher browser]`
> The UI is React. It has four tabs: chat, audit, skills and metrics. The user uploads, asks, answers two confirmation cards, and gets KPIs, an overlay and downloads: CSV, COCO and a dataset zip that Geti can import. The e2e evaluation and the benchmarks use the same REST API.

**3. API layer** `[point: FastAPI server]`
> FastAPI is the single entry point. The upload runs the first guardrail, L0: file name, magic bytes, size, zip-slip and zip bombs, a pixel budget, and only the header is read. A message returns a server-sent event stream, so the user sees the intent, the plan and every step live. Resume carries the human answer back into the paused workflow.

**4. Agent runtime** `[point: Google ADK App]`
> The core is a Google ADK app. Four plugins run on every invocation:
> - InputGuardrail does text rules and PHI redaction (L1), the Qwen3Guard safety model (L2), and a scope judge (L3).
> - ToolPolicy only lets the LLM read skill descriptions, never execute anything.
> - AuditMetrics writes every decision to a JSONL audit.
> - ReflectAndRetry handles tool errors.

**5. Workflow** `[point: workflow nodes 1 to 8]`
> The workflow is a graph of nodes:
> 1. understand turns the sentence into an intent;
> 2. make_plan builds the pipeline;
> 3. and 4. are two human-in-the-loop pauses: channels for multi-channel images, then plan approval;
> 5. to 7. start_run, the steps level by level, and finish_run;
> 8. narrate writes the answer.

**6. Deterministic core** `[point: Deterministic core row]`
> This row is the key design idea: the LLM proposes, code decides. The validator checks every plan against typed ports. The intent check makes sure the plan delivers what was asked and uses no model the user didn't ask for. Rules mode is the fallback, and the executor handles retries and fallbacks. If the LLM is down or wrong, the request still completes.

**7. Skills** `[point: Agent skills]`
> The capabilities are 14 agent skills: readers, preprocess, models, and analyse/report. Each one is a folder with a SKILL.md, a contract with typed ports, and a script. The ports run from image reference to report. models.yaml has a slot for each Geti-trained model, so swapping in a Geti model means changing a path.

**8. Models and hardware** `[point: OVMS, OpenVINO, Hardware]`
> The language models run on OpenVINO Model Server on the integrated GPU: Qwen3 8B for intent, planning and the narrative; Qwen2.5-VL as the vision check; and Qwen3Guard for safety. The vision skills run OpenVINO in-process. Everything is on CPU plus iGPU; the NPU is available but not used yet.

**9. Storage and metrics** `[point: var/, Metrics]`
> Uploads, run outputs, the audit, sessions and workflow memory are all local files. The metrics use the same contract as the HLS metrics collector, and the application KPIs are derived from the audit, so there is one instrumentation path.

**10. Close the HLD** `[point: footer]`
> In one line: upload, guardrails, intent, validated plan, human approval, local execution, and a narrative with exact numbers, all audited.

---

## Part 2: LLD, walking one request (about 6 min)

![LLD](images/lld.png)

> Now the same system at code level, following one real request: a 6-channel 16-bit OME-TIFF and the sentence "classify and measure the cells".

**Stage 1: Upload** `[point: row 1]`
> `upload()` sanitises the name and confines the path to the session folder. It streams the file in 1 MB chunks with a running SHA-256 and a hard cap. `sniff_format` decides by content, and `probe` reads only the header: 512 by 512, 6 channels, uint16. The image descriptor goes into session state and the audit.

**Stage 2: Message and guardrails** `[point: row 2]`
> `post_message` opens the event stream. `_drive` takes a per-session lock, so one session can't run two requests at once, plus a global run slot. The ADK runner first calls the guardrail plugin. L1 normalises the text and checks for injection and patient data. L2, Qwen3Guard, said allow. L3, the scope judge, said "analysis" with confidence 1.0. The audit stores a hash of the prompt, never the text.

**Stage 3: understand** `[point: row 3]`
> Two views of the intent: keyword rules, and the intent agent on Qwen3 8B, which took 11 seconds. Then grounding: anything the user didn't actually say, like a channel mapping or a backend, is dropped, and anything the user named explicitly always wins. Result: task full_analysis, measurements on, not monolithic.

**Stage 4: make_plan** `[point: row 4]`
> First a saved workflow, then memory: the same intent on the same format reuses a proven plan with no LLM call. Here memory was empty, so the planner agent ran. It can only read skill descriptions, and we tell it which skills the task requires.
> `finalise` strips anything the LLM shouldn't decide, such as numbers, backends and channel choices. Its channel suggestion becomes only a hint for the user. `repair` wires the ports by type, and `validate` checks schemas, formats and cycles.
> `[point: red loop]` Attempt 1 was rejected because it had no classification or measurement step. The errors went back to the LLM, and attempt 2 passed. If three attempts fail, the rule composer builds the plan. This run's plan has 7 steps, from reader to report.

**Stage 5: Human in the loop** `[point: row 5]`
> The image has more than three channels, so the workflow raises an ADK RequestInput. The run pauses, which is the 75 seconds in the audit, and the UI shows the card with DAPI plus markers suggested. Resume must match the pending id. ADK then replays: understand and make_plan return their recorded outputs, with zero LLM calls, in 17 milliseconds. `check_mapping` validates the answer. Then a second pause for approval; only an explicit `approved: true` runs anything.

**Stage 6: Execute** `[point: row 6, then the chips]`
> `new_run` validates the plan again, as defence in depth. `levels` groups the steps by dependency, and each level runs in parallel. In this plan every level has one step, because measurement reads the classified cells. For each step the executor tries the planned params, then the auto backend, then a fallback skill, with one retry. Outputs are mapped by type and only summaries go into events; pixels stay in the store.
> `[point: chips]` These are the typed ports: image reference, stack, tiles, detections, instances, classified instances, measurement table, report. The cell analysis itself takes under half a second. The report takes 3.4 seconds, mostly the vision model checking that this really is microscopy. Classification uses the raw 16-bit marker intensities with an Otsu threshold per marker. Result: 90 cells, 18 per phenotype, and 29 Ki-67 positive.

**Stage 7: Finish** `[point: row 7]`
> `finish_run` builds the summary and remembers the plan for next time. The reporter agent writes the narrative from the summary only, and we append the exact measured numbers from code, the quality checks, and "research use only". The final event carries the files; downloads are checked against the session's audit and confined to the run folder.

**Bottom strip** `[point: three boxes]`
> On the left, the anatomy of a skill. In the middle, the audit trail of this exact run, record by record. On the right, the time budget: about 94 seconds of compute, of which about 85 % is LLM time on the iGPU. That is why memory and rules mode matter: a repeat request skips the planner completely.

---

## Part 3: Architecture decisions (about 2 min)

> Here are the decisions that shaped the design, and why.

| # | Decision | Alternatives considered | Why | Trade-off we accept |
|---|---|---|---|---|
| 1 | **Agentic planner** composing skills, not one fixed pipeline | Hard-coded HCI DAG | The stories ask for natural-language requests across many tasks: count, classify, measure, inspect, calcium | LLM latency and variance, so decisions 3 and 4 |
| 2 | **Google ADK 2.x Workflow** (graph nodes and plugins) | Plain LLM tool loop, LangGraph | Durable HITL interrupts with replay, cross-cutting plugins, session service, Agent Skills format | Pinned to ADK 2.15.1; a newer API |
| 3 | **The LLM proposes, code decides**: typed ports, validator, repair, intent check; the LLM never runs tools | Let the agent call skills directly | An 8B model makes wiring mistakes; typed contracts make every plan checkable | A more rigid skill contract |
| 4 | **Dual mode with a rules fallback** | LLM only | Works offline or with OVMS down; gives deterministic tests (rules mode passes 47/47 e2e) | Two code paths to maintain |
| 5 | **Skill = folder** (SKILL.md + contract.json + script) | Python plugins registered in code | Add a skill with no code change; one contract feeds the planner, the validator and the tool policy | Contract discipline per skill |
| 6 | **Model slots in models.yaml** with labelled interim models | Wait for the Geti models | Unblocks the work: the whole flow runs today, and a Geti IR replaces a model by changing a path | Interim accuracy; every result is labelled |
| 7 | **Local inference**: OVMS for LLM/VLM/guard, OpenVINO in-process for vision | Cloud LLM; everything in one process | Edge privacy and Intel hardware; OVMS is OpenAI-compatible, so models can be swapped or shared | Latency on the iGPU (about 85 % of run time) |
| 8 | **Layered guardrails L0–L4 plus tool policy**; clinical questions refused; hash-only audit | A single safety model | Defence in depth: rules catch what the model misses and the reverse; research use only | More checks per request |
| 9 | **Two HITL points**: channels and approval | Fully autonomous | Channel choice is a scientific decision; nothing runs without consent; the LLM only suggests | One or two clicks per run (approval can be switched off) |
| 10 | **Keep raw 16-bit next to the 8-bit view** | Convert to 8-bit early | Models need 8-bit, but measurements and markers need the real intensities; the Geti zip ships both | Extra memory per run |
| 11 | **No pixels in events**: artifact store plus `summary()` | Pass arrays through agent state | Keeps the events small and the LLM context clean; the LLM never sees the image data | The store must be freed after each run (it is) |
| 12 | **Numbers from code, not the LLM**: exact lines appended to the narrative | Trust the reporter | Prevents invented numbers | The narrative has a fixed tail |
| 13 | **Audit JSONL as the single source** for traceability and metrics | Separate metrics instrumentation | One path; the same contract as the HLS metrics collector | JSONL needs to be rotated eventually |
| 14 | **Workflow memory** (templates plus named workflows), re-validated on recall | Always re-plan | Repeat requests skip about 64 s of planning | A stale template is possible; "replan" forces a fresh plan |
| 15 | **FastAPI + SSE** | WebSockets, polling | One-way live streaming, works through proxies, simple | No push from client to server (resume is a POST) |
| 16 | **Synthetic ground-truth evaluation** | Manual review | Exact scoring (count, F1, area, cell type, events) gives a regression gate | Real annotated slides still needed (open item) |

**Close**
> In short: flexible where it helps the user (natural language, planning, skills) and strict where it protects the result (typed validation, guardrails, HITL, exact numbers, audit). Local, swappable, and ready for the Geti models when they arrive.

---

## Quick answers if asked

- **Why is it slow?** About 85 % is the LLM on the iGPU. A memory hit or rules mode removes the planning time; the cell analysis takes under 0.4 s.
- **What if the LLM plans wrong?** The validator and intent check reject the plan, the errors go back to the LLM for up to 3 attempts, then the rule composer takes over.
- **Can the LLM run arbitrary code?** No. It only reads skill descriptions, and execution happens only through the validated plan.
- **How does a Geti model arrive?** Drop in the IR and set its path in `models.yaml`; `backend: auto` picks it up. The detector needs no code change; SAM / ResNet need a thin I/O adapter in their skill if the export layout differs from the open stand-ins.
- **Why did the plan not run in parallel?** Measurement reads the classified cells, so the chain is linear here. Independent branches do run in parallel.
- **Follow-up questions?** Known gap: each message is a new analysis. Answering over the last run summary is the next feature.
