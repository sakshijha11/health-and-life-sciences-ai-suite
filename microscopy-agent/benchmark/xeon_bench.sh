#!/usr/bin/env bash
# One-command CPU benchmark for a Xeon (or any Linux x86) host (ITEP-96814).
#
#   bash benchmark/xeon_bench.sh            # rules mode, synthetic data, 3 reps (1 warm-up)
#   REPEAT=5 bash benchmark/xeon_bench.sh
#
# Needs: Python 3.11+ and network access to PyPI (or a pre-built .venv). No GPU, no LLM server, no sample data.
# Output: benchmark/results/bench_rules_<host>_<ts>.csv + _system.json (CPU model, cores, AVX-512 / AMX flags,
# OpenVINO version). Send both files back; nothing else leaves the machine.
set -euo pipefail
cd "$(dirname "$0")/.."
VENV="${VENV:-.venv}"
if [[ ! -x "$VENV/bin/python" ]]; then
    python3 -m venv "$VENV"
    "$VENV/bin/pip" install -q --upgrade pip
    "$VENV/bin/pip" install -q -r requirements.txt
fi
lscpu | grep -E "Model name|Socket|Core\(s\) per socket|Thread\(s\) per core|NUMA node\(s\)|L3" || true
# CPU only: no LLM endpoint, so intent / planning use the deterministic rules path (the vision models are CPU anyway)
unset MICRO_LLM_BASE_URL
PYTHONPATH=src "$VENV/bin/python" benchmark/run_benchmark.py --synthetic --repeat "${REPEAT:-3}"
