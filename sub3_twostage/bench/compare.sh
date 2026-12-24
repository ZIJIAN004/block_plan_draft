#!/usr/bin/env bash
# Pruned Markov head against vLLM's DSpark: Qwen3-4B, blocks of 7, the 500 math / code validation prompts.
#   ar        no speculative decoding
#   stock     vLLM's DSpark, full Markov head at every slot, on $DRAFT
#   stock_ft  the same on $DRAFT_FT, the best drafter trained without the gate: the baseline to beat
#   top8      vLLM's own dspark_draft_topk=8: the head re-ranks the backbone's top 8 only
#   off       no Markov head: how much time the head costs and what it earns
#   bound     lossless top-8 certificate, full head on the other slots
#   gate      bound + MicroGate $GATE
# Stages: speed (closed loop), quality (all prompts, head audit; stock_b = stock again, the noise between equal runs),
# open (Poisson arrivals at fractions of stock's best request rate). One engine load per arm and repetition; the arm order
# rotates. Finished runs are skipped. Then: python -m bench.report $OUT
# Usage: tmux new -d -s gate "bash bench/compare.sh > runs/bench.log 2>&1"
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-runs/bench/r256}
DRAFT=${DRAFT:-runs/mathcode/stagefix_gate_keep0/best}
GATE=${GATE:-runs/mathcode/analysis/em_r1/gate_prevtf_lam0.2.pt}
DRAFT_FT=${DRAFT_FT:-runs/mathcode/stageft/best}
STAGES=${STAGES:-"speed quality open"}
ARMS=${ARMS:-"stock stock_ft ar top8 off bound gate"}
LEVELS=${LEVELS:-"1 2 4 8 16 32 64"}
FRACTIONS=${FRACTIONS:-"0.5 0.7 0.85 0.95"}
REPS=${REPS:-3}
GPU=${GPU:-1}
PY=${PY:-/home/mr_jiang/miniforge3/envs/minicpm_ocr/bin/python}  # vLLM 0.34
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=$PWD/bench/prune/bootstrap:$PWD
for f in "$DRAFT/config.json" "$DRAFT_FT/config.json" "$GATE"; do [ -f "$f" ] || { echo "missing $f" >&2; exit 2; }; done
mkdir -p "$OUT"
source scripts/wsl_keepalive.sh
start_wsl_keepalive "$$" </dev/null || true

wait_gpu() {
  local used
  until used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" </dev/null | tr -d ' ') \
        && [[ $used =~ ^[0-9]+$ ]] && [ "$used" -lt 1024 ]; do sleep 20; done
}

top8_draft() {  # the same weights, one more key in config.json
  local dir=$OUT/draft_top8 f
  mkdir -p "$dir"
  for f in "$PWD/$DRAFT"/*; do [ "${f##*/}" = config.json ] || ln -sfn "$f" "$dir/${f##*/}"; done
  "$PY" -c 'import json,sys; c=json.load(open(sys.argv[1])); c["dspark_draft_topk"]=8; json.dump(c,open(sys.argv[2],"w"))' \
    "$DRAFT/config.json" "$dir/config.json"
  echo "$dir"
}

run() {  # run <dir> <arm> <bench.run options...>
  local dir=$1 arm=$2 draft=$DRAFT mode="" audit=""; shift 2
  [ -f "$dir/done" ] && return 0
  case $arm in
    stock_ft) draft=$DRAFT_FT ;;
    top8) draft=$(top8_draft) ;;
    off|bound|gate) mode=$arm ;;
    ar|stock|stock_b) ;;
    *) echo "unknown arm $arm" >&2; exit 2 ;;
  esac
  case $dir in */quality/*) audit=1 ;; esac
  wait_gpu
  rm -rf "$dir"; mkdir -p "$dir"
  echo "[$(date '+%F %T')] $dir"
  if ! env ${mode:+MARKOV_GATE_MODE=$mode MARKOV_GATE_CKPT=$GATE MARKOV_GATE_STATS=$dir/head.jsonl MARKOV_GATE_AUDIT=$audit} \
       "$PY" -m bench.run --arm "$arm" --draft "$draft" --out "$dir" "$@" </dev/null > "$dir/log.txt" 2>&1; then
    echo "FAILED: $dir/log.txt"; return 1
  fi
  # drafters are trained on the outputs of layers 1/9/17/25/33, which vLLM counts from 1
  if [ "$arm" != ar ] && ! grep -qF 'auxiliary layers from config: (2, 10, 18, 26, 34)' "$dir/log.txt"; then
    echo "FAILED: $dir read other target layers than the drafter was trained on"; return 1
  fi
  touch "$dir/done"
}

rotate() {  # rotate <n> <items...>
  local n=$1 k; shift
  local items=("$@")
  for k in "${!items[@]}"; do echo -n "${items[$(((k + n) % ${#items[@]}))]} "; done
}

for stage in $STAGES; do
  echo "[$(date '+%F %T')] === $stage"
  case $stage in
    speed) for rep in $(seq 1 "$REPS"); do for arm in $(rotate "$((2 * rep))" $ARMS); do
             run "$OUT/speed/r$rep/$arm" "$arm" --levels $LEVELS
           done; done ;;
    quality) for arm in $ARMS stock_b; do run "$OUT/quality/$arm" "$arm" --quality; done ;;
    open) rates=$("$PY" -m bench.report "$OUT" --rates "$FRACTIONS") || { echo "run the speed stage first"; continue; }
          for rep in $(seq 1 "$REPS"); do for arm in $(rotate "$((2 * rep))" ${OPEN_ARMS:-stock stock_ft bound gate}); do
            run "$OUT/open/r$rep/$arm" "$arm" --rates $rates --seed "$rep"
          done; done ;;
    *) echo "unknown stage $stage" >&2; exit 2 ;;
  esac
done
"$PY" -m bench.report "$OUT"
echo "[$(date '+%F %T')] all done"
