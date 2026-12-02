#!/usr/bin/env bash
# Train the drafters in order: stage 1, stage 2 (Markov head on the frozen stage-1 best), joint.
# Joint gets EPOCHS1 + EPOCHS2 epochs, the same number of updates as the two stages together.
#
#   GPU=1 bash scripts/train.sh                                   # all three
#   GPU=1 STAGES="1 2" bash scripts/train.sh                      # a subset, in order
#   GPU=1 MAX_STEPS=20 EVAL_LIMIT=5 RUNS=runs/smoke bash scripts/train.sh   # smoke
#
# Extra train arguments: EXTRA="--max-anchors 32". Resume a stage: RESUME_<stage>=<run>/last.
set -euo pipefail
cd "$(dirname "$0")/.."
source ../sub1_specdec/scripts/wsl_keepalive.sh
start_wsl_keepalive "$$" < /dev/null || true        # one keep-alive for the whole chain

PY_BIN="${PY:-/home/mr_jiang/miniforge3/envs/speed_up/bin/python}"
TARGET="${TARGET:-/home/mr_jiang/models/Qwen3-4B}"
DATA="${DATA:-../sub1_specdec/data/responses}"
RUNS="${RUNS:-runs}"
EPOCHS1="${EPOCHS1:-3}"
EPOCHS2="${EPOCHS2:-1}"
export CUDA_VISIBLE_DEVICES="${GPU:?set GPU=0 or GPU=1}"
export PYTHONPATH="$PWD:$PWD/../sub1_specdec${PYTHONPATH:+:$PYTHONPATH}"

for stage in ${STAGES:-1 2 joint}; do
    case "$stage" in
        1)     epochs=$EPOCHS1; init=() ;;
        2)     epochs=$EPOCHS2; init=(--init-from "$RUNS/stage1/best") ;;
        joint) epochs=$((EPOCHS1 + EPOCHS2)); init=() ;;
        *)     echo "unknown stage $stage" >&2; exit 1 ;;
    esac
    out="$RUNS/stage$stage"
    resume_var="RESUME_$stage"
    extra=(${EXTRA:-})
    [ -n "${MAX_STEPS:-}" ] && extra+=(--max-steps "$MAX_STEPS")
    [ -n "${EVAL_LIMIT:-}" ] && extra+=(--eval-limit "$EVAL_LIMIT")
    [ -n "${!resume_var:-}" ] && extra+=(--resume "${!resume_var}")
    mkdir -p "$out"
    "$PY_BIN" -m tsd.train --stage "$stage" --target "$TARGET" \
        --train "$DATA/train.jsonl" --val "$DATA/val.jsonl" --out "$out" --epochs "$epochs" \
        "${init[@]}" "${extra[@]}" 2>&1 | tee -a "$out/train.log"
done
