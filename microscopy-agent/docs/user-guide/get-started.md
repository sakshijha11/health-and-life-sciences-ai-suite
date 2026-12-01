<!--hide_directive
```{eval-rst}
.. meta::
   :description: Install and run the Microscopy Agent sample application on Ubuntu with OpenVINO Model Server.
   :keywords: get started, install, microscopy agent, OpenVINO Model Server, Qwen3
```
hide_directive-->

# Get Started

## Prerequisites

| Item | Tested | Minimum |
| --- | --- | --- |
| OS | Ubuntu 24.04 | Linux x86-64 |
| CPU | Intel® Core™ Ultra 7 165HL | AVX2 |
| GPU (optional, for OVMS) | Intel® Arc™ iGPU | none (OVMS can run on CPU) |
| Python | 3.12 | 3.11 |
| Node.js (UI build only) | 20.x | 20.x |
| Docker | 27 with Compose v2 | needed for OVMS |
| RAM | 32 GB | 16 GB (rules mode), 32 GB (LLM mode) |

## Step 1: Get the code

```bash
git clone https://github.com/open-edge-platform/health-and-life-sciences-ai-suite.git
cd health-and-life-sciences-ai-suite/microscopy-agent
```

## Step 2: Install the application

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
(cd ui && npm ci && npm run build)      # builds ui/dist, served by the API
```

Behind a proxy, export `HTTPS_PROXY` before `pip` and `npm`.

## Step 3: Start the model server (LLM mode)

Skip this step to run in rules mode without an LLM.

```bash
deploy/ovms/setup_models.sh ~/ovms_models     # Qwen3-8B, Qwen2.5-VL-7B, Qwen3Guard-Gen-0.6B
docker run -d --name micro-ovms --restart unless-stopped \
  --device /dev/dri --group-add "$(getent group render | cut -d: -f3)" \
  -v ~/ovms_models:/models -p 127.0.0.1:8000:8000 \
  openvino/model_server:latest-gpu --rest_port 8000 --config_path /models/config.json
curl --noproxy '*' http://127.0.0.1:8000/v3/models
```

The first start downloads and compiles the models and takes several minutes.
On a system without a GPU, use `openvino/model_server:latest`, set
`OVMS_DEVICE=CPU` for `setup_models.sh` and remove `--device` and `--group-add`.

## Step 4: Start the application

```bash
# LLM mode
NO_PROXY=127.0.0.1,localhost MICRO_LLM_BASE_URL=http://127.0.0.1:8000/v3 \
  PYTHONPATH=src python -m microscopy_agent.server --port 8090

# or rules mode (no LLM)
PYTHONPATH=src python -m microscopy_agent.server --port 8090
```

Check that it is ready:

```bash
curl --noproxy '*' http://127.0.0.1:8090/api/health
```

In LLM mode the response shows `"reachable": true`, and `guard_served` and
`vlm_served` are `true` when the safety and vision models are served.

To run the model server and the application together with Docker Compose,
see `deploy/docker-compose.yaml`.

## Step 5: Run a first analysis

1. Open `http://127.0.0.1:8090/` in a browser and start a new session.
2. Create test images with known answers:

   ```bash
   PYTHONPATH=src python eval/run_e2e.py --write-images var/e2e_images
   ```

   `var/e2e_images/MANUAL_TESTS.md` lists each image, a sentence to type and
   the expected result.
3. Upload `var/e2e_images/multiplex.ome.tif` and type
   `classify and measure the cells`.
4. Accept the suggested channel mapping, review the plan and select **Run**.
5. Review the counts per class, the overlay and the download links. The
   **Audit** tab shows every guardrail decision, plan and step.

Other requests to try:

| Image | Request |
| --- | --- |
| `calcium.ome.tif` | `analyse the calcium traces` |
| `multiplex_wsi.dcm` | `which microscope, objective and wavelengths were used?` |
| `nuclei.png` | `segment the nuclei with StarDist` (needs `python tools/convert_stardist.py` once) |
| any image | `save this workflow as my-qc`, then later `run workflow my-qc` |

## Step 6: Run the tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q                    # unit and API tests, rules mode, offline
PYTHONPATH=src python eval/run_e2e.py        # end-to-end cases scored against ground truth
PYTHONPATH=src python -u eval/run_eval.py    # planner and guardrail evaluation
```

Add `MICRO_LLM_BASE_URL=http://127.0.0.1:8000/v3` to run the evaluation in LLM mode.
