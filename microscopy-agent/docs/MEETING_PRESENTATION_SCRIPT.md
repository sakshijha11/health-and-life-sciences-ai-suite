# Microscopy Application — Team Presentation Script

Use this as the meeting narrative. It is written for a presenter explaining the work as
principal engineer, software architect and implementation engineer.

## 1. Opening — purpose

> Today I will explain what we have built, what is already working, how it is designed,
> and how Geti or Helix fit into it. We are not presenting a diagnostic product. We are
> presenting a local research application that converts a natural-language request plus
> an image into a validated, auditable microscopy workflow.

Reference:

- [UNDERSTANDING.md](UNDERSTANDING.md)
- [HLD.md](HLD.md)
- [LLD.md](LLD.md)

## 2. Scope

> The application supports PNG/JPEG, OME-TIFF, TIFF, OME-Zarr, DICOM microscopy and
> calcium TIFF/video inputs. It can inspect, count, detect, segment, classify, measure,
> export and narrate results.

> It has three categories of capability:
>
> 1. Agent and workflow control;
> 2. microscopy skills;
> 3. OpenVINO model backends.

## 3. Architecture overview

Show `docs/images/hld.png` and explain:

> A scientist uploads an image and enters a request. FastAPI receives that request and
> runs file and text guardrails. The grounded intent system identifies the task and
> explicitly named models. Memory is checked. The planner uses the LLM or deterministic
> rules to produce a DAG. The validator checks every skill, parameter and port. The user
> approves the plan. The executor runs the skills level by level. OpenVINO runs the
> models locally. The report skill creates the output files and the audit/metrics system
> records what happened.

Architectural principle:

> The LLM proposes. Code validates. The executor runs. The human approves. The system
> records.

## 4. Skills architecture

> Every capability is a skill folder containing three parts:
>
> 1. `SKILL.md`: description and usage rules for humans and the LLM;
> 2. `references/contract.json`: machine-readable inputs, outputs and parameters;
> 3. `scripts/*.py`: implementation.

> Today the registry contains 14 skills. This is not a collection of unrelated scripts.
> The contracts allow backward composition. If the goal is a classified instance set,
> the planner finds classification, segmentation, detection, preprocessing and the reader.

Point to the diagram in `UNDERSTANDING.md` and explain typed flow:

```text
ImageRef
  -> ImageStack
  -> TileSet
  -> Detections
  -> Instances
  -> ClassifiedInstances
  -> MeasurementTable
  -> Report
```

> GVAPython or MediaPipe would replace a worker implementation only. It would have to
> produce the same typed output for the surrounding app.

## 5. Request lifecycle

> After upload, L0 verifies the file. L1 and L2 check text safety. L3 confirms that it is
> a supported microscopy request. The intent stage creates a strict data object rather
> than leaving the raw sentence for every component.

> The planner proposes a plan. The validator sends structured errors back to the LLM for
> up to three attempts. If the LLM is unavailable or all attempts fail, the rules planner
> composes the pipeline deterministically. Memory recalls only previously approved plans;
> old masks and classifications are never reused.

> The executor creates topological levels. Independent branches may run in parallel.
> It retries recoverable errors, tries auto backend fallback and contract fallbacks, writes
> artifacts, records step timings and ends in a report.

## 6. Open-model implementation

Show the HCI pipeline:

> The open model pipeline is working as a stand-in for the Geti domain models.

| Stage | Current implementation | Status |
|---|---|---|
| Detection | Classical Otsu/watershed plus RF-DETR COCO wiring | Interim/working |
| Segmentation | micro-sam vit_b_lm OpenVINO encoder and decoder | Working |
| Classification | ResNet-18 trained on BloodMNIST | Working, 8 blood-cell classes |
| Fluorescence nuclei | StarDist OpenVINO | Working |
| Calcium | Classical image-analysis methods | Working |
| Reporting | Overlay, CSV, JSON, COCO, Geti dataset zip | Working |

Be precise about evidence:

> micro-sam mask IoU was 0.966 and 0.942 in two validation checks. The ResNet test
> accuracy was 98.04%. On boxes produced by our own detect → micro-sam pipeline, it
> reached 90% on 48 cells in the scale-sweep check. It is domain-specific and should not
> be presented as a general hematology diagnostic model.

> We retrained the ResNet with zoom, shift and stain variation. The first model was 54%
> on pipeline crops. The retrained model improved this to 90% at the 1.5 crop scale.
>
> We also tested cross-domain BCCD images. RBCs were often classified as platelets
> because BloodMNIST has no mature RBC class. The model is not a substitute for Geti
> training on the target domain.

## 7. Geti and the HCI DAG

> The `geti-hci-dag` skill is the full fixed Geti pipeline. The outer contract is
> `ImageRef -> Report`. Internally it runs reader, preprocessing, detection,
> segmentation, classification, measurement and report.

> The team sometimes calls this the DCI agent. We have confirmed that `DCI` does not
> appear in Jira or the code; the implemented name is the Geti HCI DAG.

> `models.yaml` is the model registry. Today, Geti slots are null. Open stand-ins are
> configured as explicit, non-auto backends.

> A Geti RF-DETR export can use the existing RF-DETR-style detector adapter if its raw
> output matches boxes and logits. A Geti SAM export and Geti ResNet export may need thin
> I/O adapters depending on encoder/decoder layout, crop convention and output format.
> The planner, validator, HITL and report do not change.

## 8. Helix integration

> We see several possible integration boundaries. They are not mutually exclusive.

### Preferred answer if Helix provides workers

> Wrap Helix detector, SAM and ResNet as three worker skills behind our typed contracts.
> Keep our agent responsible for intent, planning, guardrails, approval, audit and report.

### If Helix provides a complete HCI pipeline

> Wrap it as `helix-hci-dag` with `ImageRef -> Report`, then convert its output to our
> masks, labels, measurements and report artifacts.

### If Helix is the front-end agent

> Expose our skills through MCP or REST so Helix can call them. This is an API integration
> and requires interface design, authentication and artifact transfer.

### Lowest coupling

> Share only the Geti IR model files and keep both applications as separate agents.

## 9. GVAPython and MediaPipe

> GVAPython and MediaPipe are candidate implementations of the three worker stages, not
> replacements for the entire agent.

> GVAPython is suitable to evaluate for GStreamer and real-time or video microscopy,
> especially calcium or live-camera workflows. MediaPipe can be evaluated for lightweight
> tracking, landmarks or a live preview. Neither automatically supports OME-Zarr,
> OME-TIFF, DICOM, native-depth channel stacks, micro-sam encoder/decoder layouts,
> morphology, Geti export or the 14-skill plan system.

> The exact architecture is: framework → adapter → typed port → existing report pipeline.

## 10. Demo script

### Demo 1: image inspection

Prompt:

> “What is in this image?”

Explain:

> It is read and inspected. It does not start detection or segmentation.

### Demo 2: SAM and ResNet

Prompt:

> “Segment the blood cells with SAM and classify the white blood cells with resnet.”

Point to:

> intent, plan, DAG, micro-sam, ResNet, overlay, CSV and audit.

Measured demo result:

> 41 detected objects in the demo mosaic. It is a test image and the classical detector
> fragments it, so the count is not clinical evidence. This is exactly why we need a
> target-domain Geti detector.

### Demo 3: Geti HCI DAG

Prompt:

> “Run the Geti HCI DAG with SAM segmentation and ResNet classification.”

Explain:

> The outer view shows one composite skill. Internally it runs the same typed pipeline.

### Demo 4: fallback

If the LLM or OVMS is unavailable:

> Switch to port 8090 rules mode. The same skill executor, report and audit continue.

## 11. Questions for VBO / Helix

Ask in this order:

1. Is Helix a fixed Geti pipeline, an agent, or both?
2. What interface does it expose: REST, MCP, Python SDK or GStreamer API?
3. Which Helix services and worker outputs are available now?
4. Which Geti detector, SAM and classifier IRs are available now?
5. What are their datasets, classes and target domains?
6. Which export format is delivered: `.xml/.bin`, encoders, decoders or all-in-one?
7. Are labels, mean and scale in `rt_info/model_info`?
8. What is SAM's prompt format and ResNet's crop convention?
9. Will you provide target-domain validation images and ground truth?
10. What is the Xeon CPU / GPU / OVMS deployment target?
11. What licences apply to models and generated datasets?

## 12. Honesty statements

Do not say:

- “the model is clinically accurate,”
- “all Geti models are available,”
- “one config change never needs code,”
- “GVAPython replaces the agent,”
- “the 41-object demo is 41 real blood cells.”

Say:

> “The architecture is complete enough to integrate workers and models. Open stand-ins
> prove the pipeline. The remaining work is target-domain Geti integration, adapter
> confirmation, validation and Helix API agreement.”

## 13. Closing

Use this closing sentence:

> “Our implementation separates planning from execution. The skills are contract-typed,
> the validator prevents broken workflows, the executor provides retry and fallback, and
> the model registry makes Geti or Helix models replaceable worker backends. We are ready
> to integrate their models or agents, but we need their interface and export details to
> complete the adapter and validation work. This is the point where reuse becomes a
> concrete engineering task rather than a rewrite.”
