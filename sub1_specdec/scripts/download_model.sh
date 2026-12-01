#!/usr/bin/env bash
# Download a model repo from ModelScope with curl (no proxy: ModelScope is fastest
# direct from the lab host, ~40 MB/s measured 2026-12-01).
#
#   bash scripts/download_model.sh Qwen/Qwen3-4B /home/mr_jiang/models/Qwen3-4B
#
# Resumable: rerun after an interruption; finished files are skipped.
set -euo pipefail
REPO="${1:?model repo, e.g. Qwen/Qwen3-4B}"
DEST="${2:?destination directory}"
BASE="https://www.modelscope.cn"
mkdir -p "$DEST"

files=$(curl -fsSL --noproxy '*' "$BASE/api/v1/models/$REPO/repo/files?Recursive=true" \
  | python3 -c "import json,sys; [print(f['Path']) for f in json.load(sys.stdin)['Data']['Files'] if f['Type']=='blob']")

for f in $files; do
  if [ -f "$DEST/$f" ]; then echo "skip $f"; continue; fi
  mkdir -p "$DEST/$(dirname "$f")"
  echo "get  $f"
  for i in 1 2 3 4 5 6; do
    if curl -fsSL --noproxy '*' --connect-timeout 20 -C - -o "$DEST/$f.part" "$BASE/models/$REPO/resolve/master/$f"; then
      mv "$DEST/$f.part" "$DEST/$f"; break
    fi
    echo "  retry $i"; sleep $((i * 5))
  done
  [ -f "$DEST/$f" ] || { echo "FAILED $f" >&2; exit 1; }
done
echo "done: $(du -sh "$DEST" | cut -f1) in $DEST"
