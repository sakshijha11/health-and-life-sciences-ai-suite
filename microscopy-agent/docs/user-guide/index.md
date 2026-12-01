<!--hide_directive
```{eval-rst}
.. meta::
   :description: Overview of the Microscopy Agent sample application, an AI agent that plans and runs microscopy image-analysis pipelines locally with OpenVINO on Intel hardware.
   :keywords: microscopy, cell analysis, AI agent, Google ADK, OpenVINO, OpenVINO Model Server, Intel iGPU, Intel Core Ultra
```
hide_directive-->

# Microscopy Agent Sample Application

<!--hide_directive
::::{container} component_header_row
<div class="component_card_widget">
  <a class="icon_github" href="https://github.com/open-edge-platform/health-and-life-sciences-ai-suite/tree/main/microscopy-agent">
     GitHub
  </a>
  <a class="icon_document" href="https://github.com/open-edge-platform/health-and-life-sciences-ai-suite/blob/main/microscopy-agent/README.md">
     Readme
  </a>
</div>
hide_directive-->

> [!NOTE]
> This application is for **reference and evaluation purposes only**. It is
> **not intended for clinical or diagnostic use** and is not validated for such
> a purpose.

<!--hide_directive :::: hide_directive-->

A researcher uploads a microscopy image and asks a question in plain English,
for example *"classify and measure the cells"*. The agent works out what is
asked, plans an analysis pipeline from a catalogue of skills, checks the plan,
asks the user to confirm it, and runs it locally on one Intel® Core™ Ultra PC.
No data leaves the machine.

- **Natural-language planning.** Qwen3-8B on OpenVINO™ Model Server (OVMS)
  turns the request into an intent and a pipeline. Every plan is checked by
  code (typed ports, formats, parameters); on errors the planner retries up to
  three times, then falls back to a deterministic rules planner.
- **Human in the loop.** The agent pauses to ask which 1-3 channels the models
  should use for images with more than three channels, and asks for approval
  before anything runs.
- **14 agent skills.** Readers (OME-Zarr, OME-TIFF, TIFF, DICOM VL microscopy,
  PNG, JPEG), preprocessing, detection, segmentation (classical or StarDist),
  classification, morphology measurement, calcium traces, reporting.
- **Layered guardrails.** File checks, text rules with PHI redaction, the
  Qwen3Guard safety model, a scope check and a vision check that the image is
  a microscopy image.
- **Exact numbers.** Counts, classes and measurements come from code. The LLM
  writes the explanation around them but cannot change them.
- **Outputs.** Per-cell CSV, overlay image, summary JSON, COCO annotations and
  a dataset zip that Intel® Geti™ can import, plus a full audit log.
- **Rules mode.** Without an LLM the same workflow runs with rule-based intent
  and planning.

<!--hide_directive
:::{toctree}
:hidden:

Get Started <get-started.md>
Application Flow <./application-flow.md>
Troubleshooting <./troubleshooting.md>
Release Notes <./release-notes.md>
Uninstall <./uninstall.md>

:::
hide_directive-->
