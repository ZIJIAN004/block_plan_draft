#!/usr/bin/env bash
# Download the raw sources and build the prompt sets (CPU only).
#
#   PY=/path/to/python bash scripts/prepare_data.sh            # both steps
#   PY=... bash scripts/prepare_data.sh download                # only download
#   PY=... bash scripts/prepare_data.sh build [extra args]      # only build
#
# HF_MIRROR=1 routes downloads through https://hf-mirror.com (for hosts where
# huggingface.co is blocked). Outputs: data/raw/ and data/prompts/.
set -euo pipefail
cd "$(dirname "$0")/.."

# On the WSL host the distro powers off when the last SSH session closes, even
# inside tmux; this holds it until this script exits (no-op elsewhere).
source scripts/wsl_keepalive.sh
start_wsl_keepalive "$$" < /dev/null || true

PY_BIN="${PY:-python}"

# tmux sessions start from the tmux server's environment, which may lack the
# login shell's proxy; without it every download hangs on the lab host.
if [ -z "${https_proxy:-}${HTTPS_PROXY:-}" ]; then
    echo "WARNING: no https_proxy in this environment. On the lab host start with" >&2
    echo "  tmux new -d -s NAME \"export https_proxy=\$https_proxy http_proxy=\$http_proxy; ...\"" >&2
fi
STEP="${1:-all}"
shift || true

if [ "${HF_MIRROR:-0}" = "1" ]; then
    export HF_ENDPOINT=https://hf-mirror.com
fi

if [ "$STEP" = "all" ] || [ "$STEP" = "download" ]; then
    "$PY_BIN" -m bpd.data.download --out data/raw
fi
if [ "$STEP" = "all" ] || [ "$STEP" = "build" ]; then
    "$PY_BIN" -m bpd.data.build_prompts --raw data/raw --out data/prompts "$@"
fi
