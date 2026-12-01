<!--hide_directive
```{eval-rst}
.. meta::
   :description: Release notes of the Microscopy Agent sample application.
   :keywords: release notes, microscopy agent, version history
```
hide_directive-->

# Release Notes

## Version 0.1.0

**Release date:** to be announced

First release of the Microscopy Agent sample application.

### New features

- Natural-language requests turned into a validated pipeline of agent skills
  with Google ADK, Qwen3-8B on OpenVINO™ Model Server, and a rules-mode
  fallback without an LLM.
- Human-in-the-loop channel mapping for images with more than three channels,
  and plan approval before execution.
- 14 agent skills: OME-Zarr, OME-TIFF, TIFF, DICOM VL microscopy, PNG and JPEG
  readers; preprocessing; detection; classical and StarDist segmentation;
  classification; morphology measurement; calcium traces; reporting; a
  high-content imaging pipeline skill; image inspection.
- Layered guardrails: upload checks, text rules with PHI redaction,
  Qwen3Guard safety model, scope check, vision check, tool allow-list and plan
  validation.
- Outputs: per-cell CSV, overlay, summary JSON, COCO annotations and a dataset
  zip that Intel® Geti™ can import; JSONL audit log per session.
- Workflow memory and named workflows.
- Web UI with live progress, audit, skills and metrics tabs.
- Unit, API and end-to-end tests with synthetic images of known ground truth,
  planner and guardrail evaluation, and a benchmark script.

### Known limitations

- Detection, segmentation and classification use interim models (classical
  methods and marker rules). Domain-trained models plug in through
  `models.yaml`.
- Tested on Intel® Core™ Ultra 7 165HL with Ubuntu 24.04 only.
- Single user, no authentication; binds to `127.0.0.1`.
- Video input is not supported.
