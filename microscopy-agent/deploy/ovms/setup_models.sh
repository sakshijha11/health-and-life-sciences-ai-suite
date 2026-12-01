#!/usr/bin/env bash
# Copyright © 2026 Intel Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Prepare the OVMS model repository for the microscopy agent (planner LLM + VLM + safety model).
#
#   deploy/ovms/setup_models.sh [MODELS_DIR]      # default ~/ovms_models
#
# * Qwen3-8B INT4 (planner, GPU) and Qwen2.5-VL-7B INT4 (VLM, GPU) are pre-converted
#   OpenVINO models pulled by OVMS itself (it also writes graph.pbtxt).
# * Qwen3Guard-Gen-0.6B (Apache-2.0, L2 guardrail) has no pre-converted IR: it is exported with
#   optimum-intel in a throw-away venv and served on CPU (guard_graph.pbtxt).
#   Llama-Guard-3-1B also works (MICRO_GUARD_MODEL) but is a gated model that needs an HF token.
# Then start OVMS with --config_path (see docker-compose.yaml). Existing models are skipped.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DIR="${1:-$HOME/ovms_models}"
IMAGE="${OVMS_IMAGE:-openvino/model_server:latest-gpu}"
mkdir -p "$DIR"

pull() {  # $1 = HF repo, $2 = extra ovms args
  if [[ -f "$DIR/$1/graph.pbtxt" ]]; then echo "skip $1"; return; fi
  # shellcheck disable=SC2086
  docker run --rm --user "$(id -u):$(id -g)" -e HTTPS_PROXY="${HTTPS_PROXY:-}" -e https_proxy="${HTTPS_PROXY:-}" \
    -v "$DIR":/models "$IMAGE" --pull --source_model "$1" --model_repository_path /models \
    --task text_generation --target_device "${OVMS_DEVICE:-GPU}" --cache_size 2 $2
}
pull OpenVINO/Qwen3-8B-int4-ov "--tool_parser hermes3"
pull OpenVINO/Qwen2.5-VL-7B-Instruct-int4-ov ""

GUARD="$DIR/Qwen/Qwen3Guard-Gen-0.6B"
if [[ ! -f "$GUARD/openvino_model.xml" ]]; then
  VENV="${EXPORT_VENV:-$HOME/ov_export_venv}"
  [[ -x "$VENV/bin/optimum-cli" ]] || { python3 -m venv "$VENV" && "$VENV/bin/pip" install -q "optimum-intel[openvino]" nncf; }
  "$VENV/bin/optimum-cli" export openvino --model Qwen/Qwen3Guard-Gen-0.6B --weight-format int8 \
    --task text-generation-with-past "$GUARD"
fi
cp "$HERE/guard_graph.pbtxt" "$GUARD/graph.pbtxt"
cp "$HERE/config.json" "$DIR/config.json"
echo "model repository ready: $DIR (config.json lists $(grep -c '"name"' "$DIR/config.json") models)"
