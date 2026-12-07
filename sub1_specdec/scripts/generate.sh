#!/usr/bin/env bash
# Generate Qwen3-4B responses for train and val prompts.
#
#   GPU=0 bash scripts/generate.sh                 # full run
#   GPU=0 LIMIT=50 bash scripts/generate.sh        # smoke test on 50 prompts per split
#   GPU=1 PROMPTS=data/mathcode/prompts OUT=data/mathcode/responses MAX_NEW=2048 bash scripts/generate.sh
#
# GPU 0 on the lab host must stay under 15 GB: the default share is 0.5 (12 GB).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/wsl_keepalive.sh
start_wsl_keepalive "$$" < /dev/null || true

PY_BIN="${PY:-/home/mr_jiang/miniforge3/envs/speed_up/bin/python}"
MODEL="${MODEL:-/home/mr_jiang/models/Qwen3-4B}"
export CUDA_VISIBLE_DEVICES="${GPU:?set GPU=0 or GPU=1}"
PROMPTS="${PROMPTS:-data/prompts}"
OUT="${OUT:-data/responses}"
[ -n "${LIMIT:-}" ] && OUT="$OUT/smoke"

for split in val train; do
    "$PY_BIN" -m bpd.gen.generate --model "$MODEL" \
        --prompts "$PROMPTS/$split.jsonl" --out "$OUT/$split.jsonl" \
        --gpu-memory-utilization "${GPU_UTIL:-0.5}" --limit "${LIMIT:-0}" \
        --max-num-batched-tokens "${MAX_BATCHED:-2048}" --max-new-tokens "${MAX_NEW:-1024}"
    "$PY_BIN" -m bpd.gen.check_responses "$OUT/$split.jsonl"
done
