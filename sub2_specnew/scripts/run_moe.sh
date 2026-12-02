#!/usr/bin/env bash
# MoE vs dense verification cost and MoE routing statistics (one GPU).
#
#   GPU=1 MOE=/path/OLMoE-1B-7B-0125-Instruct DENSE=/path/Qwen3-4B bash scripts/run_moe.sh [steps]
#
# steps (default all): routing latency_moe latency_dense report. Outputs in runs/moe/.
set -euo pipefail
cd "$(dirname "$0")/.."
source ../sub1_specdec/scripts/wsl_keepalive.sh
start_wsl_keepalive "$$" < /dev/null || true

PY_BIN="${PY:-/home/mr_jiang/miniforge3/envs/speed_up/bin/python}"
MOE="${MOE:-/home/mr_jiang/models/OLMoE-1B-7B-0125-Instruct}"
DENSE="${DENSE:-/home/mr_jiang/models/Qwen3-4B}"
RUN="${RUN:-runs/moe}"
export CUDA_VISIBLE_DEVICES="${GPU:?set GPU=0 or GPU=1}"
STEPS="${*:-routing latency_moe latency_dense report}"
mkdir -p "$RUN"

for step in $STEPS; do
    echo "== $step $(date '+%F %T')"
    case "$step" in
        routing)       "$PY_BIN" -m spn.moe_routing --model "$MOE" --run "$RUN" ${ROUTING_ARGS:-} ;;
        latency_moe)   "$PY_BIN" -m spn.moe_latency --model "$MOE" --out "$RUN/latency_moe.json" ${LATENCY_ARGS:-} ;;
        latency_dense) "$PY_BIN" -m spn.moe_latency --model "$DENSE" --out "$RUN/latency_dense.json" ${LATENCY_ARGS:-} ;;
        report)        "$PY_BIN" -m spn.moe_report "$RUN" | tee "$RUN/summary.md" ;;
        *) echo "unknown step $step" >&2; exit 1 ;;
    esac
done
