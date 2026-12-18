"""Per-dataset breakdown evaluation for white-box pruning and MicroGate checkpoints."""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from tsd.dataset import ResponseDataset, collate_single
from tsd.train import (
    build,
    draft_config,
    load_weights,
    pick_anchors,
    slots,
    target_features,
    block_logits,
)
from tsd.whitebox import (
    NEW_FEATS,
    MicroGate,
    WhiteBoxGate,
    compute_mumax,
    tsg_walk,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--target", default="/home/mr_jiang/models/Qwen3-4B")
    p.add_argument("--draft", required=True)
    p.add_argument("--mumax", default=None)
    p.add_argument("--gate", action="append", default=[], help="name=path/to/gate.pt (repeatable)")
    p.add_argument("--val", default="../data/mathcode/responses/val.jsonl")
    p.add_argument("--out", required=True)
    p.add_argument("--block-size", type=int, default=7)
    p.add_argument("--max-seq-len", type=int, default=6144)
    p.add_argument("--markov-rank", type=int, default=256, help="Markov head hidden width r; must match the draft checkpoint")
    p.add_argument("--limit", type=int, default=None)
    return p.parse_args()


def load_gate(ckpt_path, N):
    d = torch.load(ckpt_path, map_location="cuda", weights_only=True)
    g = MicroGate(len(NEW_FEATS) + N).cuda()
    g.load_state_dict(d["state"])
    g.eval()
    return WhiteBoxGate(
        g, d["mu"].cuda(), d["sd"].cuda(), N, "cuda", train_prev=d.get("train_prev", "y")
    )


def main():
    args = parse_args()
    t0 = time.time()
    N = args.block_size

    meta_rows = []
    with open(args.val) as f:
        for line in f:
            o = json.loads(line)
            meta_rows.append((o.get("source", "unknown"), int(o.get("response_tokens", 0))))

    tok = AutoTokenizer.from_pretrained(args.target)
    target = (
        AutoModelForCausalLM.from_pretrained(
            args.target, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .cuda()
        .eval()
    )
    target.requires_grad_(False)

    draft = (
        build(draft_config(target.config, N, 5, args.markov_rank, [1, 9, 17, 25, 33]), target)
        .cuda()
        .eval()
    )
    load_weights(draft, Path(args.draft), markov=True)

    if args.mumax and Path(args.mumax).exists():
        mumax = torch.load(args.mumax, map_location="cuda", weights_only=True).float()
    else:
        mumax = compute_mumax(draft.markov_head, bf16_round=True).cuda()

    dummy = WhiteBoxGate(
        MicroGate(len(NEW_FEATS) + N),
        torch.zeros(len(NEW_FEATS)),
        torch.ones(len(NEW_FEATS)),
        N,
        "cuda",
    )

    configs = {"none": (dummy, 1e9), "all_prune": (dummy, -1e9)}
    for item in args.gate:
        name, path = item.split("=", 1)
        configs[name] = (load_gate(path, N), 0.0)

    def empty_stat():
        return dict(acc=0.0, calls=0, pruned=0, valid=0, flips=0, depth=0.0, open_dead=0)

    stats = defaultdict(lambda: {k: empty_stat() for k in configs})
    meta_acc = defaultdict(lambda: dict(samples=0, blocks=0, resp_tokens=0, base_ok0=0, valid0=0))
    sources_seen = []

    ds = ResponseDataset(args.val, tok, max_seq_len=args.max_seq_len)
    with torch.no_grad():
        for si, raw in enumerate(
            DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate_single, num_workers=2)
        ):
            if args.limit is not None and si >= args.limit:
                break
            src, rtok = meta_rows[si]
            if src not in sources_seen:
                sources_seen.append(src)
            ids, mask = raw["input_ids"][0].cuda(), raw["loss_mask"][0].cuda()
            anchors = pick_anchors(mask, 64, None)
            if anchors.numel() == 0:
                continue
            pos, _, valid = slots(ids, mask, anchors, N)
            aux, last = target_features(target, ids, draft.layer_ids)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = draft.lm_head(last[pos]).float().argmax(-1)
                _, base, _ = block_logits(draft, aux, ids, anchors, pos, "ft")
            base_f = base.float()
            anc = ids[anchors]
            nb = anc.numel()
            b_ok0 = ((base_f[:, 0].argmax(-1) == y[:, 0]) & valid[:, 0]).sum().item()
            v0 = valid[:, 0].sum().item()

            for bucket in (src, "ALL"):
                m = meta_acc[bucket]
                m["samples"] += 1
                m["blocks"] += nb
                m["resp_tokens"] += rtok
                m["base_ok0"] += b_ok0
                m["valid0"] += v0

            for cname, (wbg, thr) in configs.items():
                r = tsg_walk(wbg, draft.markov_head, mumax, base_f, anc, valid, y, eps=0.0, logit_thr=thr)
                for bucket in (src, "ALL"):
                    t = stats[bucket][cname]
                    for k in t:
                        t[k] += r[k]

            if (si + 1) % 100 == 0:
                print(f"[{time.time()-t0:5.1f}s] processed {si+1}/{len(ds)}", flush=True)

    out = {}
    for bucket in sources_seen + ["ALL"]:
        m = meta_acc[bucket]
        nb = max(m["blocks"], 1)
        out[bucket] = dict(
            samples=m["samples"],
            blocks=m["blocks"],
            avg_resp_tokens=m["resp_tokens"] / max(m["samples"], 1),
            base_acc0=m["base_ok0"] / max(m["valid0"], 1),
            results={},
        )
        for cname, t in stats[bucket].items():
            nv = max(t["valid"], 1)
            out[bucket]["results"][cname] = dict(
                accept_gated=t["acc"] / nb,
                gate_on=t["calls"] / nv,
                pruned_share=t["pruned"] / nv,
                flips_per_block=t["flips"] / nb,
                walk_depth=t["depth"] / nb,
                open_dead_share=t["open_dead"] / max(t["calls"], 1),
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[{time.time()-t0:5.1f}s] wrote {out_path}")


if __name__ == "__main__":
    main()
