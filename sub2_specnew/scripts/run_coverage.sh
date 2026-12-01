#!/usr/bin/env bash
# Candidate-pool coverage on the sub1 eval sets (one GPU).
#
#   MODEL=/path/to/Qwen3-4B PY=/path/to/python CUDA_VISIBLE_DEVICES=1 bash scripts/run_coverage.sh [extra args]
#
# Needs ../sub1_specdec/data/prompts (built by sub1_specdec/scripts/prepare_data.sh).
# HF_MIRROR=1 loads MODEL through https://hf-mirror.com when it is a hub id.
# Outputs go to runs/coverage/ unless --run is given.
set -euo pipefail
cd "$(dirname "$0")/.."

# shared with sub1: keeps the WSL distro alive until this script exits (no-op elsewhere)
source ../sub1_specdec/scripts/wsl_keepalive.sh
start_wsl_keepalive "$$" < /dev/null || true

if [ "${HF_MIRROR:-0}" = "1" ]; then
    export HF_ENDPOINT=https://hf-mirror.com
fi

"${PY:-python}" -m spn.coverage --model "${MODEL:-Qwen/Qwen3-4B}" "$@"
