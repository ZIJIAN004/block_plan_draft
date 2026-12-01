#!/usr/bin/env bash
# Train a block drafter variant for Qwen3-4B.
#
#   GPU=1 VARIANT=a bash scripts/train.sh
#   GPU=1 VARIANT=a MAX_STEPS=20 EVAL_LIMIT=20 bash scripts/train.sh   # smoke test
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/wsl_keepalive.sh
start_wsl_keepalive "$$" < /dev/null || true

PY_BIN="${PY:-/home/mr_jiang/miniforge3/envs/speed_up/bin/python}"
MODEL="${MODEL:-/home/mr_jiang/models/Qwen3-4B}"
VARIANT="${VARIANT:?set VARIANT=a|b|c|d|e}"
OUT="${OUT:-runs/v_${VARIANT}}"
export CUDA_VISIBLE_DEVICES="${GPU:?set GPU=0 or GPU=1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

EXTRA_ARGS=()
[ -n "${MAX_STEPS:-}" ] && EXTRA_ARGS+=(--max-steps "$MAX_STEPS")
[ -n "${MAX_SAMPLES:-}" ] && EXTRA_ARGS+=(--max-samples "$MAX_SAMPLES")
[ -n "${EVAL_LIMIT:-}" ] && EXTRA_ARGS+=(--eval-limit "$EVAL_LIMIT")
[ -n "${EVAL_EVERY:-}" ] && EXTRA_ARGS+=(--eval-every "$EVAL_EVERY")
[ -n "${EPOCHS:-}" ] && EXTRA_ARGS+=(--epochs "$EPOCHS")
[ -n "${LOG_EVERY:-}" ] && EXTRA_ARGS+=(--log-every "$LOG_EVERY")
[ -n "${RESUME:-}" ] && EXTRA_ARGS+=(--resume "$RESUME")
[ -n "${PROFILE:-}" ] && EXTRA_ARGS+=(--profile-stages)

"$PY_BIN" -m bpd.train.train \
    --model "$MODEL" \
    --train-jsonl "${TRAIN_JSONL:-data/responses/train.jsonl}" \
    --val-jsonl "${VAL_JSONL:-data/responses/val.jsonl}" \
    --variant "$VARIANT" \
    --output-dir "$OUT" \
    "${EXTRA_ARGS[@]}"
