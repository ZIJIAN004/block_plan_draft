#!/usr/bin/env bash
# Fix stage on a finished run: Markov head only, from the ft best, backbone frozen, one run per variant,
# each to its validation plateau, starting at the lr stage 1 ended with (as ft does; FIX_LR overrides).
#
#   GPU=1 RUNS=runs/mathcode bash scripts/train_fix.sh
#   GPU=1 RUNS=runs/mathcode VARIANTS="bbwrong:0" bash scripts/train_fix.sh
#
#   GPU=1 RUNS=runs/mathcode GATE_CKPT=gate.pt VARIANTS="gate:0 gate_bbwrong:0" bash scripts/train_fix.sh
#
# VARIANTS: space-separated <select>:<keep weight>; default "bbwrong:0 c3:0 bbwrong:0.1".
# Selects gate / gate_bbwrong weight slots by a white-box gate and need GATE_CKPT (--gate-ckpt);
# with it, validation also scores gated drafting. Optional: MUMAX (--mumax-path), W2_REG (--w2-reg).
# Outputs: $RUNS/stagefix_<select>_keep<w>/. Extra train arguments: EXTRA="--eval-limit 500".
set -euo pipefail
cd "$(dirname "$0")/.."
source ../sub1_specdec/scripts/wsl_keepalive.sh
start_wsl_keepalive "$$" < /dev/null || true

PY_BIN="${PY:-/home/mr_jiang/miniforge3/envs/speed_up/bin/python}"
TARGET="${TARGET:-/home/mr_jiang/models/Qwen3-4B}"
DATA="${DATA:-../sub1_specdec/data/mathcode/responses}"
RUNS="${RUNS:?set RUNS to a run dir that has stage1/ and stageft/}"
export CUDA_VISIBLE_DEVICES="${GPU:?set GPU=0 or GPU=1}"
export PYTHONPATH="$PWD:$PWD/../sub1_specdec${PYTHONPATH:+:$PYTHONPATH}"

gate=()
[ -n "${GATE_CKPT:-}" ] && gate+=(--gate-ckpt "$GATE_CKPT")
[ -n "${MUMAX:-}" ] && gate+=(--mumax-path "$MUMAX")
[ -n "${W2_REG:-}" ] && gate+=(--w2-reg "$W2_REG")
LR="${FIX_LR:-$("$PY_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["final_lr"])' "$RUNS/stage1/done.json")}"
for v in ${VARIANTS:-bbwrong:0 c3:0 bbwrong:0.1}; do
    select="${v%%:*}"; keep="${v##*:}"
    out="$RUNS/stagefix_${select}_keep${keep}"
    mkdir -p "$out"
    "$PY_BIN" -m tsd.train --stage fix --target "$TARGET" --train "$DATA/train.jsonl" --val "$DATA/val.jsonl" \
        --out "$out" --init-from "$RUNS/stageft/best" --lr "$LR" --fix-select "$select" --fix-keep-weight "$keep" \
        ${gate[@]+"${gate[@]}"} ${EXTRA:-} > >(tee -a "$out/train.log") 2>&1 || true
    [ -f "$out/done.json" ] || { echo "fix variant $v did not finish" >&2; exit 1; }
done
