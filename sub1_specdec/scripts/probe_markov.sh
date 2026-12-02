#!/usr/bin/env bash
# Probe a released DSpark draft for Qwen3-4B on the generated val responses.
#
#   GPU=0 LIMIT=20 bash scripts/probe_markov.sh      # smoke
#   GPU=0 bash scripts/probe_markov.sh               # all 500 val responses
#
# Downloads the draft once (hf-mirror, resumable). Output: runs/probe/<name>.npz/.json/.md
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/wsl_keepalive.sh
start_wsl_keepalive "$$" < /dev/null || true

PY_BIN="${PY:-/home/mr_jiang/miniforge3/envs/speed_up/bin/python}"
TARGET="${TARGET:-/home/mr_jiang/models/Qwen3-4B}"
DRAFT_REPO="${DRAFT_REPO:-deepseek-ai/dspark_qwen3_4b_block7}"
DRAFT="${DRAFT:-/home/mr_jiang/models/$(basename "$DRAFT_REPO")}"
export CUDA_VISIBLE_DEVICES="${GPU:?set GPU=0 or GPU=1}"
NAME="${NAME:-val$([ -n "${LIMIT:-}" ] && echo "_smoke$LIMIT")}"

mkdir -p "$DRAFT"
for f in config.json model.safetensors; do
    [ -f "$DRAFT/$f" ] && continue
    curl -fL --retry 6 -C - -o "$DRAFT/$f.part" "https://hf-mirror.com/$DRAFT_REPO/resolve/main/$f"
    mv "$DRAFT/$f.part" "$DRAFT/$f"
done

"$PY_BIN" -m bpd.probe.collect --target "$TARGET" --draft "$DRAFT" \
    --responses data/responses/val.jsonl --out "runs/probe/$NAME.npz" --limit "${LIMIT:-0}" \
    --stride "${STRIDE:-1}" --aux-offset "${AUX_OFFSET:-0}"
"$PY_BIN" -m bpd.probe.report "runs/probe/$NAME.npz" --tokenizer "$TARGET" | tee "runs/probe/$NAME.md"
