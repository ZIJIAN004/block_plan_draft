"""Mirror a run's ``metrics.jsonl`` to SwanLab while the trainer writes it.

    python tsd/swan_follow.py --metrics runs/x/stage1/metrics.jsonl --name x_stage1 --pid <trainer pid>

Runs in its own Python environment (only the standard library and swanlab), so the
training environment needs no swanlab. Train records are logged as ``train/<key>``,
validation records as ``val/<key>``; list values (per-slot statistics) become
``<key>/slot<i>``. The run id and the number of lines already sent are kept next to the
metrics file, so a restarted follower continues the same run without repeating steps.
It exits once the trainer process has ended and the file has been read to its end.

API key: ``SWANLAB_API_KEY`` or the file ``~/.swanlab_key`` (``--mode offline`` needs none).
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import string
import time
from pathlib import Path

SKIP = ("type", "step", "args")


def flatten(rec: dict, prefix: str) -> dict:
    out = {}
    for k, v in rec.items():
        if k in SKIP:
            continue
        if isinstance(v, dict):
            for kk, vv in v.items():
                if isinstance(vv, (int, float)) and not isinstance(vv, bool):
                    out[f"{prefix}/{k}/{kk}"] = vv
        elif isinstance(v, list):
            for i, x in enumerate(v):
                if isinstance(x, (int, float)) and not isinstance(x, bool):
                    out[f"{prefix}/{k}/slot{i}"] = x
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[f"{prefix}/{k}"] = v
    return out


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metrics", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--pid", type=int, required=True, help="trainer process; the follower stops after it ends")
    ap.add_argument("--project", default="block-plan-draft")
    ap.add_argument("--mode", choices=("online", "offline"), default="online")
    ap.add_argument("--poll", type=float, default=10.0)
    args = ap.parse_args()

    if args.mode == "online" and not os.environ.get("SWANLAB_API_KEY"):
        key_file = Path.home() / ".swanlab_key"
        if not key_file.is_file():
            raise SystemExit("set SWANLAB_API_KEY or write ~/.swanlab_key (or use --mode offline)")
        os.environ["SWANLAB_API_KEY"] = key_file.read_text().strip()

    run_dir = args.metrics.parent
    run_dir.mkdir(parents=True, exist_ok=True)
    id_file, sent_file = run_dir / "swanlab_run_id.txt", run_dir / "swanlab_sent.txt"
    if not id_file.is_file():
        id_file.write_text("".join(secrets.choice(string.ascii_lowercase + string.digits) for _ in range(12)) + "\n")
    sent = int(sent_file.read_text()) if sent_file.is_file() else 0

    import swanlab
    swanlab.init(project=args.project, name=args.name, id=id_file.read_text().strip(), resume="allow",
                 mode=args.mode, log_dir=str(run_dir / "swanlab"))

    while True:
        ended = not alive(args.pid)       # checked before reading, so nothing written after it is missed
        lines = args.metrics.read_text("utf-8").splitlines(keepends=True) if args.metrics.is_file() else []
        done = [ln for ln in lines if ln.endswith("\n")]  # a half-written last line waits for the next pass
        for ln in done[sent:]:
            rec = json.loads(ln)
            prefix = "val" if rec.get("type") == "val" else "train"
            metrics = flatten(rec, prefix)
            if metrics:
                swanlab.log(metrics, step=int(rec["step"]))
        if len(done) > sent:
            sent = len(done)
            sent_file.write_text(f"{sent}\n")
        if ended:
            break
        time.sleep(args.poll)
    swanlab.finish()
    print(f"swan_follow: {sent} records sent for {args.name}", flush=True)


if __name__ == "__main__":
    main()
