"""Target-model I/O: greedy trajectories and per-layer hidden states (transformers)."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

import torch


def load_model(path: str, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa")
    model.to(device).eval()
    return model, tok


def prompt_ids(tok, messages: list[dict]) -> list[int]:
    """Chat-formatted prompt with thinking disabled (same setting as the sub1 responses)."""
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok(text, add_special_tokens=False)["input_ids"]


def stop_ids(model, tok) -> set[int]:
    eos = model.generation_config.eos_token_id
    ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) if eos is not None else set()
    if tok.eos_token_id is not None:
        ids.add(tok.eos_token_id)
    return ids


@torch.no_grad()
def generate(model, tok, recs: list[dict], cache: Path, max_new: int, batch_size: int,
             max_prompt: int) -> list[dict]:
    """Greedy responses for ``recs``; cached per id in ``cache`` (jsonl) and reused.

    Each returned item: {id, set, prompt_ids, response_ids}; the response ends with the
    first stop token (kept) or after ``max_new`` tokens. Prompts longer than
    ``max_prompt`` tokens are skipped and reported.
    """
    done: dict[str, dict] = {}
    if cache.exists():
        for line in cache.read_text("utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("max_new") == max_new:
                    done[r["id"]] = r
    todo, skipped = [], 0
    for r in recs:
        if r["id"] in done:
            continue
        ids = prompt_ids(tok, r["messages"])
        if len(ids) > max_prompt:
            skipped += 1
            continue
        todo.append((r, ids))
    if skipped:
        print(f"  skipped {skipped} prompts longer than {max_prompt} tokens", flush=True)
    todo.sort(key=lambda x: len(x[1]))
    stops = stop_ids(model, tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else next(iter(stops))
    dev = next(model.parameters()).device
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open("a", encoding="utf-8") as f:
        for b in range(0, len(todo), batch_size):
            batch = todo[b:b + batch_size]
            width = max(len(ids) for _, ids in batch)
            inp = torch.full((len(batch), width), pad, dtype=torch.long)
            att = torch.zeros_like(inp)
            for i, (_, ids) in enumerate(batch):          # left padding
                inp[i, width - len(ids):] = torch.tensor(ids)
                att[i, width - len(ids):] = 1
            out = model.generate(input_ids=inp.to(dev), attention_mask=att.to(dev), max_new_tokens=max_new,
                                 do_sample=False, temperature=None, top_p=None, top_k=None,
                                 pad_token_id=pad)[:, width:].tolist()
            for (r, ids), gen in zip(batch, out):
                resp = []
                for t in gen:
                    resp.append(t)
                    if t in stops:
                        break
                item = {"id": r["id"], "set": r["set"], "max_new": max_new, "prompt_ids": ids, "response_ids": resp}
                f.write(json.dumps(item) + "\n")
                done[r["id"]] = item
            f.flush()
            print(f"  generated {min(b + batch_size, len(todo))}/{len(todo)}", flush=True)
    return [{**done[r["id"]], "set": r["set"]} for r in recs if r["id"] in done]


@contextmanager
def capture(model, layers: list[int]):
    """Record the residual stream after decoder layers ``layers`` (1-based) and the final
    norm output. Yields a dict filled on the next forward: {l: [T, d], "final": [T, d]}."""
    store: dict = {}
    handles = []
    blocks = model.model.layers

    def save(key):
        def hook(_mod, _inp, out):
            store[key] = (out[0] if isinstance(out, tuple) else out)[0]
        return hook

    for l in layers:
        handles.append(blocks[l - 1].register_forward_hook(save(l)))
    handles.append(model.model.norm.register_forward_hook(save("final")))
    try:
        yield store
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def hidden_states(model, ids: list[int], layers: list[int], start: int) -> dict:
    """One teacher-forced forward over ``ids``; returns the captured states from ``start`` on."""
    dev = next(model.parameters()).device
    with capture(model, layers) as store:
        model.model(input_ids=torch.tensor([ids], device=dev), use_cache=False)
    return {k: v[start:] for k, v in store.items()}
