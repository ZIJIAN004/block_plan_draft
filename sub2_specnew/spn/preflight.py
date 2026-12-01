"""Check that the model folder, the sub1 prompt sets and the libraries fit spn.coverage.

    python -m spn.preflight --model /home/mr_jiang/models/Qwen3-4B          # files only, no GPU
    python -m spn.preflight --model /home/mr_jiang/models/Qwen3-4B --load   # + load on GPU, hook/alignment check

Prints one line per check (OK / WARN / FAIL) and exits 1 if any check failed.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from .data import DEFAULT_PROMPTS, read_jsonl

FAILED = []


def report(ok: bool | None, what: str) -> None:
    tag = {True: "OK  ", False: "FAIL", None: "WARN"}[ok]
    print(f"[{tag}] {what}", flush=True)
    if ok is False:
        FAILED.append(what)


def ver(s: str) -> tuple[int, ...]:
    return tuple(int(x) for x in s.split("+")[0].split(".")[:2] if x.isdigit())


def check_libs() -> None:
    try:
        import torch
        report(True, f"torch {torch.__version__}, cuda available={torch.cuda.is_available()}")
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            gb = 1 << 30
            report(free / gb >= 18 or None,
                   f"GPU {torch.cuda.get_device_name()} free {free / gb:.1f} / {total / gb:.1f} GB "
                   "(default --batch-size 16 peaks near 17.5 GB; use 8 or 4 below that)")
    except ImportError:
        report(False, "torch not installed")
    try:
        import transformers
        v = transformers.__version__
        report(ver(v) >= (4, 56), f"transformers {v} (need >= 4.56 for from_pretrained(dtype=...) and Qwen3)")
    except ImportError:
        report(False, "transformers not installed")


def check_model_dir(path: str) -> None:
    p = Path(path)
    if not p.is_dir():
        report(None, f"--model {path} is not a local folder; it will be fetched from the hub")
        return
    cfg_f = p / "config.json"
    if not cfg_f.exists():
        report(False, f"{cfg_f} missing")
        return
    cfg = json.loads(cfg_f.read_text("utf-8"))
    report(cfg.get("model_type") == "qwen3",
           f"model_type={cfg.get('model_type')} layers={cfg.get('num_hidden_layers')} "
           f"hidden={cfg.get('hidden_size')} vocab={cfg.get('vocab_size')} tie={cfg.get('tie_word_embeddings')}")
    parts = list(p.rglob("*.part"))
    report(not parts, f"no unfinished downloads (*.part): {len(parts)} found" + (f", e.g. {parts[0].name}" if parts else ""))
    idx = p / "model.safetensors.index.json"
    if idx.exists():
        shards = sorted(set(json.loads(idx.read_text("utf-8"))["weight_map"].values()))
        missing = [s for s in shards if not (p / s).exists()]
        sizes = sum((p / s).stat().st_size for s in shards if (p / s).exists()) / (1 << 30)
        report(not missing, f"{len(shards)} safetensors shards, {sizes:.2f} GB"
               + (f"; missing {missing}" if missing else ""))
    else:
        report((p / "model.safetensors").exists(), "model.safetensors present (no index)")
    for f in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        report((p / f).exists(), f"{f} present")


def check_tokenizer(path: str) -> None:
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(path)
    except Exception as e:  # noqa: BLE001
        report(False, f"tokenizer load: {type(e).__name__}: {e}")
        return
    text = tok.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    report("<think>\n\n</think>" in text, "chat template honours enable_thinking=False (empty think block)")
    report(tok.pad_token_id is not None, f"pad_token={tok.pad_token!r} id={tok.pad_token_id}, eos id={tok.eos_token_id}")


def check_prompts(d: Path) -> None:
    if not d.is_dir():
        report(False, f"prompt folder {d} missing (run sub1_specdec/scripts/prepare_data.sh)")
        return
    ev = sorted((d / "eval").glob("*.jsonl"))
    counts = {f.stem: len(read_jsonl(f)) for f in ev}
    groups = Counter(s.split("_", 1)[0] for s in counts)
    report(bool(ev), f"{len(ev)} eval sets: " + ", ".join(f"{g} x{n}" for g, n in sorted(groups.items())))
    small = {k: v for k, v in counts.items() if v < 20}
    report(not small or None, "every eval set has >= 20 records (default --per-set)"
           + (f"; short: {small}" if small else ""))
    val = d / "val.jsonl"
    if not val.exists():
        report(False, f"{val} missing (calibration split)")
        return
    recs = read_jsonl(val)
    langs = Counter(r.get("lang") for r in recs)
    report(len(recs) >= 200, f"val.jsonl {len(recs)} records over {len(langs)} languages (default --calib-n 200)")
    bad = [r.get("id") for r in recs[:50] + [r for f in ev for r in read_jsonl(f)[:5]]
           if not {"id", "messages"} <= set(r) or not r["messages"]]
    report(not bad, "records carry id + messages" + (f"; bad e.g. {bad[:3]}" if bad else ""))


def check_load(path: str, prompts: Path, layer: int) -> None:
    import torch
    from .model_io import generate, hidden_states, load_model
    model, tok = load_model(path, "cuda")
    report(True, f"model loaded, {torch.cuda.memory_allocated() / (1 << 30):.2f} GB allocated, "
                 f"dtype {next(model.parameters()).dtype}, {len(model.model.layers)} layers")
    files = sorted((prompts / "eval").glob("mgsm_en*.jsonl")) or sorted((prompts / "eval").glob("*.jsonl"))
    rec = read_jsonl(files[0])[0]
    tmp = Path("runs/preflight/traj.jsonl")
    if tmp.exists():
        tmp.unlink()
    t = generate(model, tok, [{**rec, "set": files[0].stem}], tmp, 32, 1, 2048)[0]
    p, r = t["prompt_ids"], t["response_ids"]
    hs = hidden_states(model, p + r, [layer], len(p) - 1)
    n = len(r)
    report(hs[layer].shape[0] == n + 1 and hs["final"].shape == hs[layer].shape,
           f"hooks: layer {layer} {tuple(hs[layer].shape)}, final {tuple(hs['final'].shape)} (expect ({n + 1}, d))")
    with torch.no_grad():
        top1 = model.lm_head(hs["final"][:n]).argmax(-1).tolist()
        direct = model.model.norm(hs[layer][:n]).abs().mean().item()
    match = sum(a == b for a, b in zip(top1, r)) / n
    report(match >= 0.9, f"row i of the teacher-forced pass predicts r_i: argmax match {match:.3f} over {n} tokens")
    report(direct > 0, "lens on an intermediate layer runs")
    print("  response:", tok.decode(r)[:160].replace("\n", " "))
    print(f"  peak GPU {torch.cuda.max_memory_allocated() / (1 << 30):.2f} GB")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    ap.add_argument("--load", action="store_true", help="also load the model on cuda and run one response")
    ap.add_argument("--layer", type=int, default=24)
    args = ap.parse_args()
    check_libs()
    check_model_dir(args.model)
    check_tokenizer(args.model)
    check_prompts(args.prompts)
    if args.load and not FAILED:
        check_load(args.model, args.prompts, args.layer)
    print(f"\n{len(FAILED)} failed" + (": " + "; ".join(FAILED) if FAILED else ""))
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
