"""Train and calibrate one verification-length head on collected blocks (scripts/collect_conf_data.py). No LLM is loaded.

    PYTHONPATH=. python scripts/train_conf_heads.py --arch dspark --train-dir D/train --val-dir D/val --out runs/conf/dspark
    PYTHONPATH=. python scripts/train_conf_heads.py --arch global --feat-mode prune_only ... --out runs/conf/prune_only
    PYTHONPATH=. python scripts/train_conf_heads.py --arch block_mlp ... --out runs/conf/block_mlp
    PYTHONPATH=. python scripts/train_conf_heads.py --arch prune_linear ... --out runs/conf/prune_linear

The validation responses are split in two: val_select picks the epoch (lowest value of the head's own loss), val_calib fits
the temperatures. Written to <out>: best_raw.pt, best_calibrated.pt (the same weights with the temperatures) and
train_metrics.json. The metrics on val_calib flatter the calibrated head, whose temperatures were fitted there.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from tsd.conf_sched import (DSPARK_LABEL_MODES, FEAT_MODES, MONOTONE_MODES, DSparkConfidenceHead, GlobalSurvivalHead,
                            PruneBlockMLPHead, PruneLinearHead, compute_survival_metrics, dspark_conf_loss, fit_sts,
                            global_survival_loss)

HEADS = {c.arch: c for c in (DSparkConfidenceHead, GlobalSurvivalHead, PruneBlockMLPHead, PruneLinearHead)}


def load_meta(path: str | Path) -> dict:
    return torch.load(Path(path) / "meta.pt", map_location="cpu", weights_only=True)


def estimated_hidden_bytes(meta: dict) -> int:
    return int(meta["num_blocks"]) * int(meta["block_size"]) * int(meta["hidden_size"]) * 2


def load_shards(path: str | Path, shard_names: list[str], need_h: bool, total_blocks: int | None = None) -> dict:
    """Load ``shard_names`` into contiguous CPU tensors without a 2x ``torch.cat`` memory spike."""
    path = Path(path)
    if total_blocks is not None:
        out, sources, off = {}, [], 0
        for name in shard_names:
            shard = torch.load(path / name, map_location="cpu", weights_only=True)
            if not need_h:
                shard.pop("h", None)
            m = len(shard["sources"])
            if not out:
                out = {k: torch.empty((total_blocks, *v.shape[1:]), dtype=v.dtype)
                       for k, v in shard.items() if k != "sources"}
            for k, buf in out.items():
                buf[off:off + m].copy_(shard[k])
            sources.extend(shard["sources"])
            off += m
            del shard
        if off != total_blocks:
            out = {k: v[:off].clone() for k, v in out.items()}
        out["sources"] = sources
        return out
    shards = []
    for name in shard_names:
        shard = torch.load(path / name, map_location="cpu", weights_only=True)
        if not need_h:
            shard.pop("h", None)
        shards.append(shard)
    if len(shards) == 1:
        return shards[0]
    data = {k: torch.cat([s[k] for s in shards]) for k in shards[0] if k != "sources"}
    data["sources"] = [x for s in shards for x in s["sources"]]
    return data


def load_cache(path: str | Path, need_h: bool) -> tuple[dict, dict]:
    """(meta, preallocated contiguous shards); hidden states are omitted unless ``need_h``."""
    meta = load_meta(path)
    if need_h and not meta["save_hidden"]:
        raise ValueError(f"{path} was collected without hidden states, which this head needs")
    return meta, load_shards(path, meta["shards"], need_h, total_blocks=meta["num_blocks"])


def needs_hidden(head) -> bool:
    return head.uses_h


def head_inputs(head, meta: dict, data: dict, idx, device, prev: str = "rollout") -> dict:
    """Keyword inputs of ``head`` for the blocks ``idx``."""
    x = {}
    if needs_hidden(head):
        x["h"] = data["h"][idx].to(device)
    if head.uses_w1:
        x["w1_prev"] = meta["markov_w1"][data[f"prev_{prev}"][idx].long()].to(device)
    if head.uses_prune:
        x["prune_feats"] = data["prune_feats"][idx].to(device)
    return x


def step_logits(head, x: dict) -> torch.Tensor:
    return head.raw_logits(**x) if head.arch == "dspark" else head.forward_step_logits(**x)["hazard_logits"]


@torch.no_grad()
def predict(fn, head, meta, data, idx, device, prev="rollout", batch=8192) -> torch.Tensor:
    """fn(head, inputs) of the blocks ``idx`` in eval mode, on the CPU."""
    head.eval()
    return torch.cat([fn(head, head_inputs(head, meta, data, i, device, prev)).cpu() for i in idx.split(batch)])


@torch.no_grad()
def predict_from_dir(fn, head, meta: dict, path: str | Path, idx: torch.Tensor, device, prev="rollout",
                     batch=8192) -> torch.Tensor:
    """Streaming counterpart of ``predict``: reads one shard at a time (O(1 shard) RAM) while preserving ``idx`` order."""
    head.eval()
    path = Path(path)
    need_h = needs_hidden(head)
    pos = torch.full((meta["num_blocks"],), -1, dtype=torch.long)
    pos[idx] = torch.arange(len(idx), dtype=torch.long)
    out, off = None, 0
    for name in meta["shards"]:
        shard = torch.load(path / name, map_location="cpu", weights_only=True)
        m = len(shard["sources"])
        dst_all = pos[off:off + m]
        local = (dst_all >= 0).nonzero()[:, 0]
        if len(local):
            if not need_h:
                shard.pop("h", None)
            dst = dst_all[local]
            for loc_b, dst_b in zip(local.split(batch), dst.split(batch)):
                res = fn(head, head_inputs(head, meta, shard, loc_b, device, prev)).cpu()
                if out is None:
                    out = torch.empty((len(idx), *res.shape[1:]), dtype=res.dtype)
                out[dst_b] = res
        off += m
        del shard
    if out is None:
        raise ValueError("empty index tensor in predict_from_dir")
    return out


def predict_survival(head, meta, data, idx, device, prev="rollout") -> torch.Tensor:
    return predict(lambda m, x: m.prefix_survival(**x), head, meta, data, idx, device, prev)


def predict_survival_from_dir(head, meta: dict, path: str | Path, idx: torch.Tensor, device,
                              prev="rollout") -> torch.Tensor:
    return predict_from_dir(lambda m, x: m.prefix_survival(**x), head, meta, path, idx, device, prev)


def split_val(sample_id: torch.Tensor, calib_ratio: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(select, calib) block indices. Whole responses go to one side, since the blocks of a response are not independent
    (single blocks if there is only one response). calib_ratio 1 uses every block for both."""
    if not 0 < calib_ratio <= 1:
        raise ValueError(f"calib ratio {calib_ratio} is not in (0, 1]")
    n = len(sample_id)
    if calib_ratio == 1:
        return torch.arange(n), torch.arange(n)
    groups, member = sample_id.unique(return_inverse=True)
    if len(groups) < 2:
        groups, member = torch.arange(n), torch.arange(n)
    if len(groups) < 2:
        raise ValueError("one validation block cannot be split")
    k = min(max(round(calib_ratio * len(groups)), 1), len(groups) - 1)
    calib = torch.zeros(len(groups), dtype=torch.bool)
    calib[torch.randperm(len(groups), generator=torch.Generator().manual_seed(seed))[:k]] = True
    return (~calib[member]).nonzero()[:, 0], calib[member].nonzero()[:, 0]


def dspark_targets(data: dict, idx, label_mode: str, slot_mask: str, prev: str) -> tuple[torch.Tensor, torch.Tensor]:
    """(c*, mask) [B, N]. greedy_01 is eq. 8 at temperature 0: 1 where the drafted token is the target's. c_i is a chance
    given that everything before slot i was accepted, hence the mask ``alive``: only the slots where that holds."""
    valid, z = data["valid"][idx], data["z_surv"][idx]
    if label_mode == "greedy_01":
        c = (data["draft_toks"][idx] == data["target_y"][idx]).float()
    else:
        c = data[f"tv_cstar_{prev}"][idx].float()
    if slot_mask == "auto":
        slot_mask = "alive" if label_mode == "greedy_01" else "valid"
    if slot_mask == "alive":
        valid = valid & torch.cat([torch.ones_like(z[:, :1]), z[:, :-1]], 1)
    return c, valid


def build_head(args, meta: dict):
    prune = dict(block_size=meta["block_size"], prune_dim=len(meta["prune_feats"]), feat_slice=args.feat_slice)
    if args.arch == "prune_linear":
        return PruneLinearHead(**prune)
    if args.arch == "block_mlp":
        return PruneBlockMLPHead(**prune, hidden_dim=args.mlp_hidden, n_hidden=args.mlp_layers, dropout=args.mlp_dropout)
    shape = dict(block_size=meta["block_size"], hidden_size=meta["hidden_size"], markov_rank=meta["markov_rank"])
    if args.arch == "dspark":
        return DSparkConfidenceHead(**shape, bias=args.dspark_bias)
    return GlobalSurvivalHead(**shape, feat_mode=args.feat_mode, monotone_mode=args.monotone_mode,
                              prune_dim=len(meta["prune_feats"]), d_model=args.d_model, n_layers=args.n_layers,
                              n_heads=args.n_heads, ffn_dim=args.ffn_dim, dropout=args.dropout)


def _streaming_prune_stats(path: str | Path, meta: dict) -> tuple[torch.Tensor, torch.Tensor]:
    path = Path(path)
    dim = len(meta["prune_feats"])
    s1 = torch.zeros(dim, dtype=torch.float64)
    s2 = torch.zeros(dim, dtype=torch.float64)
    count = 0
    for name in meta["shards"]:
        shard = torch.load(path / name, map_location="cpu", weights_only=True)
        seen = shard["prune_feats"][shard["valid"]].double()
        s1 += seen.sum(0)
        s2 += (seen * seen).sum(0)
        count += len(seen)
        del shard
    if count == 0:
        raise ValueError(f"{path} has no valid slots for prune_feats normalization")
    mu = s1 / count
    var = (s2 / count - mu * mu).clamp_min(0.0)
    return mu.float(), var.sqrt().float()


def train(args) -> dict:
    if args.nll_weight < 0 or args.utility_weight < 0:
        raise ValueError("--nll-weight and --utility-weight must be non-negative")
    if args.arch == "dspark" and (args.nll_weight > 0 or args.utility_weight > 0):
        raise ValueError("--nll-weight and --utility-weight do not apply to --arch dspark")
    if args.nll_weight > 0 and not (args.arch == "global" and args.monotone_mode == "pmf"):
        raise ValueError("--nll-weight needs --arch global --monotone-mode pmf")
    if args.feat_slice is not None and args.arch not in ("block_mlp", "prune_linear"):
        raise ValueError(f"--feat-slice applies only to --arch block_mlp and prune_linear, not {args.arch}")
    if (args.arch == "dspark" and args.dspark_label_mode == "greedy_01"
            and args.dspark_slot_mask == "valid" and args.dspark_prev == "tf"):
        raise ValueError("greedy_01 labels come from rollout tokens; do not pair --dspark-slot-mask valid with --dspark-prev tf")
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device.replace("auto", "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    meta, val_meta = load_meta(args.train_dir), load_meta(args.val_dir)
    head = build_head(args, meta).to(device)
    need_h = needs_hidden(head)
    if need_h and not meta["save_hidden"]:
        raise ValueError(f"{args.train_dir} was collected without hidden states, which this head needs")
    if need_h and not val_meta["save_hidden"]:
        raise ValueError(f"{args.val_dir} was collected without hidden states, which this head needs")
    if any(meta[k] != val_meta[k] for k in ("block_size", "hidden_size", "markov_rank", "prune_feats")) or not torch.equal(
            meta["markov_w1"], val_meta["markov_w1"]):
        raise ValueError("train and validation data come from different drafts")

    max_ram_bytes = int(getattr(args, "max_ram_gb", 4.0) * (1024 ** 3))
    stream_train = need_h and estimated_hidden_bytes(meta) > max_ram_bytes
    stream_val = need_h and estimated_hidden_bytes(val_meta) > max_ram_bytes
    data = None if stream_train else load_shards(args.train_dir, meta["shards"], need_h, total_blocks=meta["num_blocks"])
    val = load_shards(args.val_dir, val_meta["shards"], need_h and not stream_val, total_blocks=val_meta["num_blocks"])

    prev = args.dspark_prev if args.arch == "dspark" else "rollout"
    gamma = args.gamma if args.gamma >= 0 else (float(meta["block_size"]) if args.arch == "dspark" else 0.0)
    if head.uses_prune:
        if stream_train:
            mu, sd = _streaming_prune_stats(args.train_dir, meta)
        else:
            seen = data["prune_feats"][data["valid"]].double()
            mu, sd = seen.mean(0).float(), seen.std(0, correction=0).float()
        head.set_prune_norm(mu, sd)

    def loss_of(d: dict, m: dict, idx) -> torch.Tensor:
        x = head_inputs(head, m, d, idx, device, prev)
        if args.arch == "dspark":
            c, mask = dspark_targets(d, idx, args.dspark_label_mode, args.dspark_slot_mask, prev)
            return dspark_conf_loss(head.raw_logits(**x), c.to(device), mask.to(device), gamma)
        return global_survival_loss(head.forward_step_logits(**x), d["z_surv"][idx].to(device), d["valid"][idx].to(device),
                                    gamma, args.nll_weight, args.utility_weight)[0]

    @torch.no_grad()
    def mean_val_loss(idx: torch.Tensor) -> float:
        head.eval()
        if not stream_val:
            return sum(loss_of(val, val_meta, i).item() * len(i) for i in idx.split(8192)) / len(idx)
        pos = torch.full((val_meta["num_blocks"],), -1, dtype=torch.long)
        pos[idx] = torch.arange(len(idx), dtype=torch.long)
        total_loss, off = 0.0, 0
        for name in val_meta["shards"]:
            shard = torch.load(Path(args.val_dir) / name, map_location="cpu", weights_only=True)
            m = len(shard["sources"])
            local = (pos[off:off + m] >= 0).nonzero()[:, 0]
            for loc_b in local.split(8192):
                total_loss += loss_of(shard, val_meta, loc_b).item() * len(loc_b)
            off += m
            del shard
        return total_loss / len(idx)

    select, calib = split_val(val["sample_id"], args.calib_ratio, args.seed)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    rng = torch.Generator().manual_seed(args.seed)
    n = meta["num_blocks"]
    buf_shards = 1
    if stream_train:
        per_shard_bytes = max(estimated_hidden_bytes(meta) // max(len(meta["shards"]), 1), 1)
        buf_shards = max(1, int((max_ram_bytes * 0.5) // per_shard_bytes))
    history, best, best_ckpt = [], math.inf, None
    for epoch in range(1, args.epochs + 1):
        head.train()
        total = 0.0
        if not stream_train:
            for idx in torch.randperm(n, generator=rng).split(args.batch_size):
                loss = loss_of(data, meta, idx)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
        else:
            order = torch.randperm(len(meta["shards"]), generator=rng).tolist()
            for start in range(0, len(order), buf_shards):
                names = [meta["shards"][i] for i in order[start:start + buf_shards]]
                buf = load_shards(args.train_dir, names, True)
                m = len(buf["valid"])
                for idx in torch.randperm(m, generator=rng).split(args.batch_size):
                    loss = loss_of(buf, meta, idx)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    total += loss.item() * len(idx)
                del buf
        history.append(dict(epoch=epoch, train_loss=total / n, val_loss=mean_val_loss(select)))
        print(f"epoch {epoch} train {history[-1]['train_loss']:.4f} val {history[-1]['val_loss']:.4f}", flush=True)
        if history[-1]["val_loss"] < best:
            best, best_ckpt = history[-1]["val_loss"], head.to_ckpt_dict(dict(epoch=epoch))
    if best_ckpt is None:
        raise RuntimeError("no epoch had a finite validation loss")

    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    head = HEADS[args.arch].from_ckpt_dict(best_ckpt, device)
    extra = dict(epoch=best_ckpt["epoch"], train_config=config)
    torch.save(head.to_ckpt_dict(extra), out / "best_raw.pt")
    splits = dict(val_select=select, val_calib=calib)
    metrics = {name: {} for name in splits}

    def val_predict(fn, idx: torch.Tensor) -> torch.Tensor:
        if stream_val:
            return predict_from_dir(fn, head, val_meta, args.val_dir, idx, device)
        return predict(fn, head, val_meta, val, idx, device)

    def measure(kind: str) -> None:
        for name, idx in splits.items():
            q = val_predict(lambda m, x: m.prefix_survival(**x), idx)
            metrics[name][kind] = compute_survival_metrics(q, val["z_surv"][idx], val["valid"][idx])

    measure("raw")
    # the calibration runs on the deployed input, the previous tokens of the rollout
    temps, sts = fit_sts(val_predict(step_logits, calib), val["z_surv"][calib], val["valid"][calib])
    head.set_temperatures(temps)
    torch.save(head.to_ckpt_dict(extra), out / "best_calibrated.pt")
    measure("calibrated")
    result = dict(config=config, gamma=gamma, params=sum(p.numel() for p in head.parameters()),
                  blocks=dict(train=n, val_select=len(select), val_calib=len(calib)), history=history,
                  best_epoch=best_ckpt["epoch"], temperatures=temps.tolist(), sts=sts, metrics=metrics)
    (out / "train_metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-dir", type=Path, required=True)
    ap.add_argument("--val-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--calib-ratio", type=float, default=0.5, help="1: select and calibrate on all of --val-dir")
    ap.add_argument("--arch", choices=sorted(HEADS), required=True)
    ap.add_argument("--gamma", type=float, default=-1.0,
                    help="slot weight exp(-i/gamma), 0 = equal weights; default: the block size for dspark, else 0")
    ap.add_argument("--dspark-label-mode", choices=DSPARK_LABEL_MODES, default="greedy_01")
    ap.add_argument("--dspark-slot-mask", choices=("auto", "alive", "valid"), default="auto",
                    help="auto: alive for greedy_01, valid for tv_soft")
    ap.add_argument("--dspark-prev", choices=("rollout", "tf"), default="rollout",
                    help="previous tokens in training: the draft's own or the target's; they differ only behind a miss, "
                         "where the greedy_01 label always refers to the draft's own")
    ap.add_argument("--dspark-bias", action="store_true")
    ap.add_argument("--feat-mode", choices=FEAT_MODES, default="prune_only")
    ap.add_argument("--monotone-mode", choices=MONOTONE_MODES, default="hazard")
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--ffn-dim", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--mlp-hidden", type=int, default=128, help="width of the hidden layers of block_mlp")
    ap.add_argument("--mlp-layers", type=int, default=2, help="number of hidden layers of block_mlp")
    ap.add_argument("--mlp-dropout", type=float, default=0.0)
    ap.add_argument("--feat-slice", type=int, default=None,
                    help="block_mlp and prune_linear: use only the first so many pruning features; 6 = the backbone's own")
    ap.add_argument("--nll-weight", type=float, default=0.0, help="only for --arch global --monotone-mode pmf")
    ap.add_argument("--utility-weight", type=float, default=0.0, help="not for --arch dspark")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-ram-gb", type=float, default=4.0,
                    help="stream shards in RAM buffers when hidden states exceed this budget (GB)")
    ap.add_argument("--device", default="auto", help="cpu, cuda or auto")
    return ap.parse_args(argv)


def main(argv=None) -> dict:
    return train(parse_args(argv))


if __name__ == "__main__":
    main()
