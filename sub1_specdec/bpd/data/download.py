"""Download the raw source files, pinned to the commit current at download time.

    python -m bpd.data.download --out data/raw

Behind a blocked Hugging Face, set ``HF_ENDPOINT=https://hf-mirror.com`` first;
this script reads it. Every repo's resolved commit sha is written to
``<out>/manifest.json`` so a rebuild can pin the same data (``--revisions``).

Sizes (2026-12-01): WildChat-1M 14 parquet shards, about 3.4 GB in total. Every
shard is needed because Korean, Japanese and Vietnamese are rare. Aya train
137 MB, the rest a few MB.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .langs import LANGS

REPOS = {
    "wildchat": "allenai/WildChat-1M",
    "aya": "CohereLabs/aya_dataset",
    "arena": "CohereLabs/m-ArenaHard",
    "mgsm": "juletxara/mgsm",
    "wmt": "google/wmt24pp",
}


def wanted_files(key: str, all_files: list[str]) -> list[str]:
    """The files of one repo that the build needs."""
    if key == "wildchat":
        return sorted(f for f in all_files if f.startswith("data/train-") and f.endswith(".parquet"))
    if key == "aya":
        return ["data/train-00000-of-00001.parquet"]
    if key == "arena":
        return [f"{l.arena}/test-00000-of-00001.parquet" for l in LANGS.values()]
    if key == "mgsm":
        return [f"{l.mgsm}/test-00000-of-00001.parquet" for l in LANGS.values() if l.mgsm]
    if key == "wmt":
        return [f"{l.wmt}.jsonl" for l in LANGS.values() if l.wmt]
    raise KeyError(key)


def with_retries(fn, *args, attempts: int = 6, **kwargs):
    """Retry a Hub call: proxies on the lab host drop TLS connections now and then."""
    import time
    for i in range(attempts):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # network errors come from several libraries
            if i == attempts - 1:
                raise
            wait = 5 * 2 ** i
            print(f"  retry {i + 1}/{attempts - 1} in {wait}s after {type(exc).__name__}: {exc}", flush=True)
            time.sleep(wait)


def repo_revision(endpoint: str, repo: str, revision: str) -> dict:
    """Commit sha and full file list of a dataset repo in one API call (stdlib only)."""
    import urllib.request
    with urllib.request.urlopen(f"{endpoint}/api/datasets/{repo}/revision/{revision}", timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch(endpoint: str, repo: str, sha: str, path: str, dest: Path, chunk: int = 1 << 20) -> None:
    """Plain HTTP download of one repo file (honours https_proxy), resumable via ``.part``.

    huggingface_hub's own transfer stalled behind the lab host's proxy while curl
    through the same proxy ran at ~12 MB/s, so file bytes go through urllib.
    """
    import urllib.request

    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(f"{endpoint}/datasets/{repo}/resolve/{sha}/{path}",
                                 headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req, timeout=60) as resp:
        if have and resp.status != 206:   # server ignored the range: start over
            have = 0
        total = have + int(resp.headers.get("Content-Length") or 0)
        next_report = have + (100 << 20)
        with part.open("ab" if have else "wb") as f:
            while True:
                buf = resp.read(chunk)
                if not buf:
                    break
                f.write(buf)
                have += len(buf)
                if have >= next_report:
                    print(f"    {have >> 20} / {total >> 20} MB", flush=True)
                    next_report += 100 << 20
    if total and have != total:
        raise IOError(f"{path}: got {have} of {total} bytes")
    part.rename(dest)
    print(f"    done {have >> 20} MB", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/raw"))
    ap.add_argument("--only", nargs="*", choices=sorted(REPOS), help="download only these sources")
    ap.add_argument("--revisions", type=Path, help="manifest.json of an earlier download to pin commits")
    args = ap.parse_args()

    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    pinned = json.loads(args.revisions.read_text("utf-8"))["repos"] if args.revisions else {}
    manifest_path = args.out / "manifest.json"
    manifest = json.loads(manifest_path.read_text("utf-8")) if manifest_path.exists() else {"repos": {}}
    manifest["hf_endpoint"] = os.environ.get("HF_ENDPOINT", "https://huggingface.co")

    for key in args.only or sorted(REPOS):
        repo = REPOS[key]
        info = with_retries(repo_revision, endpoint, repo, pinned.get(key, {}).get("sha") or "main")
        sha = info["sha"]
        files = wanted_files(key, [s["rfilename"] for s in info["siblings"]])
        local = args.out / key
        for f in files:
            print(f"[{key}] {repo}@{sha[:8]} {f}", flush=True)
            with_retries(fetch, endpoint, repo, sha, f, local / f)
        manifest["repos"][key] = {"repo": repo, "sha": sha, "files": files}
        args.out.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), "utf-8")
    print(f"manifest: {manifest_path}")


if __name__ == "__main__":
    main()
