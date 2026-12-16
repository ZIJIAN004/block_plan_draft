#!/usr/bin/env bash
# Train the drafters in order, each to its validation plateau:
#   1      backbone alone
#   2      Markov head on the frozen stage-1 best
#   ft     backbone + Markov head, from the stage-2 best, starting at stage 1's final lr (FT_LR overrides)
#   joint  backbone + Markov head from random weights, for exactly as many updates as 1 + 2 + ft took
# The fix stage (Markov head only, on the ft best, optionally weighted by a white-box gate via
# --gate-ckpt) runs from scripts/train_fix.sh.
#
#   GPU=1 bash scripts/train.sh                                   # all four
#   GPU=1 STAGES="2 ft joint" bash scripts/train.sh               # a suffix, in order
#   GPU=1 MAX_STEPS=20 EVAL_LIMIT=5 EXTRA="--eval-every 10" RUNS=runs/smoke bash scripts/train.sh   # smoke
#
# MAX_STEPS fixes the updates of every stage (smoke); JOINT_STEPS overrides the joint budget.
# Extra train arguments: EXTRA="--max-anchors 32". Resume a stage: RESUME_<stage>=<run>/last.
# TRACKER=swanlab mirrors each stage's metrics.jsonl to SwanLab with tsd/swan_follow.py, run by
# SWAN_PY (an env that has swanlab; the training env does not need it); SWAN_MODE=offline to keep it local.
set -euo pipefail
cd "$(dirname "$0")/.."
source ../sub1_specdec/scripts/wsl_keepalive.sh
start_wsl_keepalive "$$" < /dev/null || true        # one keep-alive for the whole chain

PY_BIN="${PY:-/home/mr_jiang/miniforge3/envs/speed_up/bin/python}"
TARGET="${TARGET:-/home/mr_jiang/models/Qwen3-4B}"
DATA="${DATA:-../sub1_specdec/data/responses}"
RUNS="${RUNS:-runs}"
export CUDA_VISIBLE_DEVICES="${GPU:?set GPU=0 or GPU=1}"
export PYTHONPATH="$PWD:$PWD/../sub1_specdec${PYTHONPATH:+:$PYTHONPATH}"

done_field() {   # done_field <stage> <key>: a field of a finished stage's done.json
    "$PY_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$RUNS/stage$1/done.json" "$2"
}
steps_of() { done_field "$1" steps; }

for stage in ${STAGES:-1 2 ft joint}; do
    extra=(${EXTRA:-})
    case "$stage" in
        1)     init=() ;;
        2)     init=(--init-from "$RUNS/stage1/best") ;;
        ft)    init=(--init-from "$RUNS/stage2/best")    # starts at the lr stage 1 ended with
               extra+=(--lr "${FT_LR:-$(done_field 1 final_lr)}") ;;
        joint) init=()
               budget="${JOINT_STEPS:-$(( $(steps_of 1) + $(steps_of 2) + $(steps_of ft) ))}"
               extra+=(--max-steps "$budget") ;;
        *)     echo "unknown stage $stage" >&2; exit 1 ;;
    esac
    out="$RUNS/stage$stage"
    resume_var="RESUME_$stage"
    [ -n "${MAX_STEPS:-}" ] && extra+=(--max-steps "$MAX_STEPS")
    [ -n "${EVAL_LIMIT:-}" ] && extra+=(--eval-limit "$EVAL_LIMIT")
    [ -n "${!resume_var:-}" ] && extra+=(--resume "${!resume_var}")
    mkdir -p "$out"
    "$PY_BIN" -m tsd.train --stage "$stage" --target "$TARGET" \
        --train "$DATA/train.jsonl" --val "$DATA/val.jsonl" --out "$out" \
        "${init[@]}" "${extra[@]}" > >(tee -a "$out/train.log") 2>&1 &
    trainer=$!
    follower=""
    if [ "${TRACKER:-none}" = swanlab ]; then
        "${SWAN_PY:-/home/mr_jiang/miniforge3/envs/minicpm_ocr/bin/python}" tsd/swan_follow.py \
            --metrics "$out/metrics.jsonl" --name "$(basename "$RUNS")_stage$stage" --pid "$trainer" \
            --project "${SWAN_PROJECT:-block-plan-draft}" --mode "${SWAN_MODE:-online}" >> "$out/swan_follow.log" 2>&1 &
        follower=$!
    fi
    wait "$trainer" || true
    [ -n "$follower" ] && { wait "$follower" || echo "swan_follow for stage $stage failed, see $out/swan_follow.log" >&2; }
    [ -f "$out/done.json" ] || { echo "stage $stage did not finish" >&2; exit 1; }
done
