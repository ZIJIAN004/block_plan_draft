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


# All network traffic goes through curl: behind the lab host's proxy, Python's TLS
# (huggingface_hub/httpx and urllib alike) kept timing out, while curl through the
# same proxy ran at ~12 MB/s. curl honours https_proxy by itself.
CURL = ["curl", "-fsSL", "--connect-timeout", "20", "--retry", "5", "--retry-all-errors", "--retry-delay", "3"]


def repo_revision(endpoint: str, repo: str, revision: str) -> dict:
    """Commit sha and full file list of a dataset repo in one API call."""
    import subprocess
    out = subprocess.run(CURL + ["-m", "120", f"{endpoint}/api/datasets/{repo}/revision/{revision}"],
                         check=True, capture_output=True).stdout
    return json.loads(out.decode("utf-8"))


def fetch(endpoint: str, repo: str, sha: str, path: str, dest: Path) -> None:
    """Download one repo file, resuming an earlier ``.part`` (curl -C -)."""
    import subprocess

    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    # No curl --retry here: a retry after a mid-transfer drop does not resume and
    # corrupts the file. ``with_retries`` reruns this function, and ``-C -``
    # resumes from the .part on disk.
    url = f"{endpoint}/datasets/{repo}/resolve/{sha}/{path}"
    subprocess.run(["curl", "-fsSL", "--connect-timeout", "20", "-C", "-", "-o", str(part), url], check=True)
    if path.endswith(".parquet"):
        with part.open("rb") as h:
            h.seek(-4, 2)
            if h.read(4) != b"PAR1":
                part.unlink()
                raise IOError(f"{path}: truncated download (no parquet footer), will refetch")
    part.rename(dest)
    print(f"    done {dest.stat().st_size >> 20} MB", flush=True)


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
