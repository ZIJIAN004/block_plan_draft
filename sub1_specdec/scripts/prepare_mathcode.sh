#!/usr/bin/env bash
# Download the math / code sources and build their prompt sets (CPU only).
#
#   HF_MIRROR=1 bash scripts/prepare_mathcode.sh             # download + build
#   bash scripts/prepare_mathcode.sh build [extra args]      # only build
#
# Outputs: data/mathcode/raw, data/mathcode/prompts. Responses afterwards:
#   GPU=1 PROMPTS=data/mathcode/prompts OUT=data/mathcode/responses bash scripts/generate.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/wsl_keepalive.sh
start_wsl_keepalive "$$" < /dev/null || true

PY_BIN="${PY:-/home/mr_jiang/miniforge3/envs/speed_up/bin/python}"
[ "${HF_MIRROR:-0}" = "1" ] && export HF_ENDPOINT=https://hf-mirror.com
STEP="${1:-all}"
shift || true
if [ "$STEP" = "all" ] || [ "$STEP" = "download" ]; then
    "$PY_BIN" -m bpd.data.mathcode download --raw data/mathcode/raw
fi
if [ "$STEP" = "all" ] || [ "$STEP" = "build" ]; then
    "$PY_BIN" -m bpd.data.mathcode build --raw data/mathcode/raw --out data/mathcode/prompts "$@"
fi
