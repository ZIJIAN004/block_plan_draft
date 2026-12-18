"""Fit white-box MicroGates (prev=tf) on a trained draft checkpoint and evaluate
fixed g > 0.5 gated walk, pruned-all, and backbone-only drafting on the val split."""
import argparse
import json
import time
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
    make_x,
    compute_mumax,
    head_tensors,
    base_stats,
    probe8,
    feasible,
    survival,
    tsg_walk,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--target", default="/home/mr_jiang/models/Qwen3-4B")
    p.add_argument("--draft", required=True)
    p.add_argument("--mumax", default=None)
    p.add_argument("--data", default="../data/mathcode/responses")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--lambdas", default="0.1,0.2,0.3,0.4")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--block-size", type=int, default=7)
    p.add_argument("--max-seq-len", type=int, default=6144)
    p.add_argument("--markov-rank", type=int, default=256, help="Markov head hidden width r; must match the draft checkpoint")
    p.add_argument("--train-limit", type=int, default=None)
    p.add_argument("--val-limit", type=int, default=None)
    return p.parse_args()


def el_loss(g, a, b, valid, lam):
    q = torch.where(valid, a + g * (b - a), torch.zeros_like(g))
    return (-q.cumprod(1).sum(1) + lam * (g * valid).sum(1)).mean()


def fit_gate(F, feas, b_ok, m_ok, valid, lam, N, epochs=8, bs=2048):
    fv = F[valid]
    mu, sd = fv.mean(0).cuda(), fv.std(0).clamp_min(1e-6).cuda()
    x = make_x(F.cuda(), mu, sd, N)
    fe = feas.float().cuda()
    a, b, vv = b_ok.float().cuda(), m_ok.float().cuda(), valid.cuda()
    g = MicroGate(len(NEW_FEATS) + N).cuda()
    opt = torch.optim.AdamW(g.parameters(), lr=3e-3, weight_decay=1e-4)
    steps = epochs * ((len(F) + bs - 1) // bs)
    warm, t = steps // 3, 0
    for _ in range(epochs):
        for bi in torch.randperm(len(F), device="cuda").split(bs):
            l = lam * min(1.0, t / max(warm, 1))
            gg = torch.sigmoid(g(x[bi])) * fe[bi]
            loss = el_loss(gg, a[bi], b[bi], vv[bi], l)
            opt.zero_grad()
            loss.backward()
            opt.step()
            t += 1
    g.eval()
    return WhiteBoxGate(g, mu, sd, N, "cuda", train_prev="y")


def main():
    args = parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    N = args.block_size
    t0 = time.time()
    torch.manual_seed(0)

    def log(*a):
        print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)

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
        log(f"loaded mumax from {args.mumax}: mean={mumax.mean():.4f} max={mumax.max():.4f}")
    else:
        mumax = compute_mumax(draft.markov_head, bf16_round=True).cuda()
        torch.save(mumax.cpu(), out / "mumax.pt")
        log(f"computed mumax: mean={mumax.mean():.4f} max={mumax.max():.4f}")

    w1, w2, w2m = head_tensors(draft.markov_head)

    def iter_records(split, limit):
        ds = ResponseDataset(f"{args.data}/{split}.jsonl", tok, max_seq_len=args.max_seq_len)
        for si, raw in enumerate(
            DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate_single, num_workers=2)
        ):
            if limit is not None and si >= limit:
                break
            ids, mask = raw["input_ids"][0].cuda(), raw["loss_mask"][0].cuda()
            anchors = pick_anchors(mask, 64, None)
            if anchors.numel() == 0:
                continue
            pos, _, valid = slots(ids, mask, anchors, N)
            aux, last = target_features(target, ids, draft.layer_ids)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = draft.lm_head(last[pos]).float().argmax(-1)
                _, base, _ = block_logits(draft, aux, ids, anchors, pos, "ft")
            yield si, ids[anchors], y, base.float(), valid

    cache_path = out / "train_feats.pt"
    if cache_path.exists():
        trn = torch.load(cache_path, map_location="cpu", weights_only=True)
        log(f"loaded cached train features: {len(trn['valid'])} blocks")
    else:
        acc = {k: [] for k in ("Fy", "feas_y", "b_ok", "m_ok", "valid")}
        with torch.no_grad():
            for si, anc, y, base, valid in iter_records("train", args.train_limit):
                bt = base.argmax(-1)
                prev_y = torch.cat([anc[:, None], y[:, :-1]], 1)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    mk_y = (base + draft.markov_head(prev_y).float()).argmax(-1)
                bs = base_stats(base)
                f10, sl, g8, s8, ph, _ = probe8(bs, prev_y, w1, w2, w2m, mumax)
                acc["Fy"].append(torch.cat([f10, survival(ph).unsqueeze(-1)], -1).cpu())
                acc["feas_y"].append(feasible(sl, g8, s8, 0.0).cpu())
                acc["b_ok"].append((bt == y).cpu())
                acc["m_ok"].append((mk_y == y).cpu())
                acc["valid"].append(valid.cpu())
                if si % 500 == 0:
                    log(f"extract train {si}")
        trn = {k: torch.cat(v) for k, v in acc.items()}
        torch.save(trn, cache_path)
        feas_share = (trn["feas_y"] & trn["valid"]).float().sum() / trn["valid"].float().sum()
        log(f"extracted train: {len(trn['valid'])} blocks, feas_share={feas_share:.4f}")

    lambdas = [float(x) for x in args.lambdas.split(",") if x.strip()]
    gates = {}
    for lam in lambdas:
        wbg = fit_gate(
            trn["Fy"], trn["feas_y"], trn["b_ok"], trn["m_ok"], trn["valid"],
            lam, N, epochs=args.epochs,
        )
        ckpt_path = out / f"gate_prevtf_lam{lam}.pt"
        torch.save(
            dict(
                state=wbg.gate.state_dict(),
                mu=wbg.mu.cpu(),
                sd=wbg.sd.cpu(),
                lam=lam,
                feats=list(NEW_FEATS),
                train_prev="y",
            ),
            ckpt_path,
        )
        gates[lam] = wbg
        log(f"saved {ckpt_path}")

    del trn
    torch.cuda.empty_cache()

    totals = {
        k: dict(acc=0.0, calls=0, pruned=0, valid=0, flips=0, depth=0.0, open_dead=0)
        for k in [f"lam{l}" for l in lambdas] + ["all_prune", "none"]
    }
    nb = 0
    dummy_all = WhiteBoxGate(
        MicroGate(len(NEW_FEATS) + N),
        torch.zeros(len(NEW_FEATS)),
        torch.ones(len(NEW_FEATS)),
        N,
        "cuda",
    )
    with torch.no_grad():
        for si, anc, y, base, valid in iter_records("val", args.val_limit):
            nb += anc.numel()
            for lam, wbg in gates.items():
                r = tsg_walk(wbg, draft.markov_head, mumax, base, anc, valid, y, eps=0.0, logit_thr=0.0)
                t = totals[f"lam{lam}"]
                for k in t:
                    t[k] += r[k]
            r_all = tsg_walk(dummy_all, draft.markov_head, mumax, base, anc, valid, y, eps=0.0, logit_thr=-1e9)
            for k in totals["all_prune"]:
                totals["all_prune"][k] += r_all[k]
            r_none = tsg_walk(dummy_all, draft.markov_head, mumax, base, anc, valid, y, eps=0.0, logit_thr=1e9)
            for k in totals["none"]:
                totals["none"][k] += r_none[k]
            if si % 100 == 0:
                log(f"val walk {si}")

    summary = dict(
        draft=args.draft,
        mumax_mean=mumax.mean().item(),
        mumax_max=mumax.max().item(),
        blocks=nb,
        results={},
    )
    for name, t in totals.items():
        nv = max(t["valid"], 1)
        summary["results"][name] = dict(
            accept_gated=t["acc"] / max(nb, 1),
            gate_on=t["calls"] / nv,
            pruned_share=t["pruned"] / nv,
            flips_per_block=t["flips"] / max(nb, 1),
            walk_depth=t["depth"] / max(nb, 1),
            open_dead_share=t["open_dead"] / max(t["calls"], 1),
        )
        r = summary["results"][name]
        log(
            f"VAL {name:10s}: acc={r['accept_gated']:.4f} on={r['gate_on']:.4f} "
            f"pruned={r['pruned_share']:.4f} depth={r['walk_depth']:.4f} open_dead={r['open_dead_share']:.4f}"
        )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    log("E-STEP DONE")


if __name__ == "__main__":
    main()
