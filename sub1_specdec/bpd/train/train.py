"""Online trainer for Qwen3-4B block drafters (from scratch, frozen target).

    python -m bpd.train.train --model /home/mr_jiang/models/Qwen3-4B \
        --train-jsonl data/responses/train.jsonl --val-jsonl data/responses/val.jsonl \
        --variant a --output-dir runs/exp_a
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from .dataset import ResponseDataset, collate_single
from .model import BlockDrafter, DraftConfig, TargetFeatureExtractor

VARIANTS: dict[str, dict[str, Any]] = {
    "a": {"markov_mode": "full", "cond_mode": "none"},
    "b": {"markov_mode": "none", "cond_mode": "none"},
    "c": {"markov_mode": "none", "cond_mode": "topk"},
    "d": {"markov_mode": "sub",  "cond_mode": "topk"},
    "e": {"markov_mode": "none", "cond_mode": "oracle"},
}


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--train-jsonl", type=Path, required=True)
    p.add_argument("--val-jsonl", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, required=True)

    p.add_argument("--variant", choices=tuple(VARIANTS), default="a")
    p.add_argument("--num-layers", type=int, default=5)
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--markov-rank", type=int, default=256)
    p.add_argument("--markov-sub-k", type=int, default=1024)
    p.add_argument("--cond-topk", type=int, default=32)

    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--max-anchors", type=int, default=64)
    p.add_argument("--loss-chunk-blocks", type=int, default=16)
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--eval-limit", type=int, default=0)

    # Optimization defaults matching the DSpark recipe (lr 3e-4, ce 0.1 + tv 0.9, gamma 4.0)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.02)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--ce-weight", type=float, default=0.1)
    p.add_argument("--tv-weight", type=float, default=0.9)
    p.add_argument("--decay-gamma", type=float, default=4.0)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=0, help="run validation every N opt steps (0 = epoch end only)")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--select-metric", choices=("eal", "accept_len"), default="eal")
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--profile-stages", action="store_true")
    args = p.parse_args(argv)
    if args.epochs < 1 or args.grad_accum < 1 or args.max_anchors < 1 or args.grad_clip <= 0:
        p.error("epochs, grad-accum, max-anchors must be >= 1 and grad-clip > 0")
    return args


def set_seed(seed: int) -> torch.Generator:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return torch.Generator().manual_seed(seed)


def cuda_time(enabled: bool) -> float:
    if not enabled or not torch.cuda.is_available():
        return 0.0
    torch.cuda.synchronize()
    return time.perf_counter()


def accumulate_metrics(sums: dict[str, float], metrics: dict[str, float]) -> None:
    for k, v in metrics.items():
        if k.endswith("_sum") or k.endswith("_total"):
            sums[k] = sums.get(k, 0.0) + float(v)


def reduce_metrics(sums: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in sums.items():
        if k.endswith("_sum"):
            name = k[:-4]
            tot = sums.get(name + "_total", 0.0)
            if tot > 0:
                out[name] = v / tot
    return out


def trainable_state(model: BlockDrafter) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.named_parameters() if v.requires_grad}


def atomic_torch_save(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def save_checkpoint(out_dir: Path, model: BlockDrafter, info: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(out_dir / "model.pt", {"config": model.cfg.to_dict(), "trainable": trainable_state(model)})
    tmp_info = out_dir / "train_info.json.tmp"
    tmp_info.write_text(json.dumps(info, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp_info, out_dir / "train_info.json")


def print_metrics(tag: str, metrics: dict[str, float]) -> None:
    keys = [k for k in metrics if k.split("/")[-1] in ("loss", "ce", "tv", "eal", "accept_len", "samples")]
    print(f"{tag} " + " ".join(f"{k}={metrics[k]:.4f}" for k in keys), flush=True)
    pos = sorted(
        (int(k.split("/")[-1].split("_")[1]), v)
        for k, v in metrics.items()
        if k.split("/")[-1].startswith("pos_") and k.endswith("_acc")
    )
    if pos:
        print(f"{tag} pos_acc " + " ".join(f"{p}:{v:.3f}" for p, v in pos), flush=True)
    langs = sorted((k.split("eal_", 1)[1], v) for k, v in metrics.items() if "eal_" in k)
    if langs:
        print(f"{tag} by_lang_eal " + " ".join(f"{lg}:{v:.3f}" for lg, v in langs), flush=True)


@torch.no_grad()
def evaluate(
    model: BlockDrafter,
    extractor: TargetFeatureExtractor,
    loader: DataLoader,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    sums: dict[str, float] = {}
    lang_sums: dict[str, dict[str, float]] = defaultdict(dict)
    n = 0
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(args.seed)
        for raw in loader:
            input_ids = raw["input_ids"].to(device)
            loss_mask = raw["loss_mask"].to(device)
            aux, last = extractor(input_ids)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model.forward_blocks(aux, input_ids, loss_mask, last, max_anchors=args.max_anchors)
                if out is None:
                    continue
                _, metrics = model.compute_loss_and_metrics(
                    out,
                    ce_weight=args.ce_weight,
                    tv_weight=args.tv_weight,
                    gamma=args.decay_gamma,
                    loss_chunk_blocks=args.loss_chunk_blocks,
                    eval_greedy_rollout=True,
                    checkpoint_chunks=False,
                )
            accumulate_metrics(sums, metrics)
            accumulate_metrics(lang_sums[raw["lang"]], metrics)
            n += 1
            if args.eval_limit and n >= args.eval_limit:
                break
    model.train(was_training)
    res = {f"val/{k}": v for k, v in reduce_metrics(sums).items()}
    res["val/samples"] = float(n)
    for lg, lsums in sorted(lang_sums.items()):
        lred = reduce_metrics(lsums)
        if "eal" in lred:
            res[f"val/eal_{lg}"] = lred["eal"]
    return res


def main(argv=None) -> None:
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for training")
    device = torch.device("cuda:0")
    generator = set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_log = args.output_dir / "metrics.jsonl"

    from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    target = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa")
    target.to(device).eval()
    for p in target.parameters():
        p.requires_grad_(False)

    v_spec = VARIANTS[args.variant]
    cfg = DraftConfig.from_target_config(
        target.config,
        num_hidden_layers=args.num_layers,
        block_size=args.block_size,
        markov_mode=v_spec["markov_mode"],
        markov_rank=args.markov_rank,
        markov_sub_k=args.markov_sub_k,
        cond_mode=v_spec["cond_mode"],
        cond_topk=args.cond_topk,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(args.seed)
        model = BlockDrafter(cfg, allocate_verifier_tensors=False).to(device)
    model.attach_target(target)

    extractor = TargetFeatureExtractor(target, cfg.target_layer_ids)
    train_set = ResponseDataset(args.train_jsonl, tokenizer, max_seq_len=args.max_seq_len, max_samples=args.max_samples)
    val_set = (
        ResponseDataset(args.val_jsonl, tokenizer, max_seq_len=args.max_seq_len, max_samples=args.max_samples)
        if args.val_jsonl
        else None
    )
    val_loader = (
        DataLoader(val_set, batch_size=1, shuffle=False, collate_fn=collate_single, num_workers=2)
        if val_set is not None
        else None
    )

    params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in params)
    print(
        f"variant={args.variant} markov={cfg.markov_mode} cond={cfg.cond_mode} "
        f"layers={cfg.num_hidden_layers} block_size={cfg.block_size} aux={list(cfg.target_layer_ids)} "
        f"trainable={n_trainable / 1e6:.1f}M train={len(train_set)} val={len(val_set) if val_set else 0}",
        flush=True,
    )

    if args.eval_only:
        if args.resume is not None:
            st = torch.load(args.resume, map_location="cpu", weights_only=False)
            model.load_state_dict(st["trainable"], strict=False)
        assert val_loader is not None
        val_m = evaluate(model, extractor, val_loader, args, device)
        print_metrics("eval_only", val_m)
        (args.output_dir / "eval_only.json").write_text(json.dumps(val_m, indent=2) + "\n", encoding="utf-8")
        return

    loader = DataLoader(train_set, batch_size=1, shuffle=True, collate_fn=collate_single,
                        generator=generator, num_workers=2)
    updates_per_epoch = math.ceil(len(loader) / args.grad_accum)
    total_updates = args.epochs * updates_per_epoch
    if args.max_steps:
        total_updates = min(total_updates, args.max_steps)
    warmup = max(1, round(total_updates * args.warmup_ratio))

    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay, fused=True)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup, total_updates)

    start_epoch, opt_step, global_step = 0, 0, 0
    best: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []
    if args.resume is not None:
        st = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(st["trainable"], strict=False)
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        random.setstate(st["rng"]["python"])
        torch.set_rng_state(st["rng"]["torch"])
        torch.cuda.set_rng_state_all(st["rng"]["cuda"])
        generator.set_state(st["rng"]["loader"])
        start_epoch, opt_step, global_step = st["epoch"] + 1, st["opt_step"], st["global_step"]
        best, history = st["best"], st["history"]
        print(f"resumed {args.resume}: next epoch {start_epoch}, opt_step {opt_step}", flush=True)

    def log_jsonl(row: dict[str, Any]) -> None:
        with metrics_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")

    select = f"val/{args.select_metric}"
    model.train()
    optimizer.zero_grad(set_to_none=True)
    started, start_global = time.perf_counter(), global_step
    stop = False

    for epoch in range(start_epoch, args.epochs):
        window: dict[str, float] = {}
        epoch_sums: dict[str, float] = {}
        timing: dict[str, float] = {}
        accum_count = 0

        for step, raw in enumerate(loader):
            group_start = step - step % args.grad_accum
            group_size = min(args.grad_accum, len(loader) - group_start)
            is_group_end = (step - group_start + 1) == group_size

            input_ids = raw["input_ids"].to(device)
            loss_mask = raw["loss_mask"].to(device)

            t0 = cuda_time(args.profile_stages)
            aux, last = extractor(input_ids)
            t1 = cuda_time(args.profile_stages)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model.forward_blocks(aux, input_ids, loss_mask, last, max_anchors=args.max_anchors)
                if out is not None:
                    loss, metrics = model.compute_loss_and_metrics(
                        out,
                        ce_weight=args.ce_weight,
                        tv_weight=args.tv_weight,
                        gamma=args.decay_gamma,
                        loss_chunk_blocks=args.loss_chunk_blocks,
                        eval_greedy_rollout=False,
                        checkpoint_chunks=True,
                    )
            t2 = cuda_time(args.profile_stages)

            if out is not None:
                (loss / group_size).backward()
                t3 = cuda_time(args.profile_stages)
                accum_count += 1
                accumulate_metrics(window, metrics)
                accumulate_metrics(epoch_sums, metrics)
                for k, dt_s in (("t_target", t1 - t0), ("t_draft_fwd", t2 - t1), ("t_draft_bwd", t3 - t2)):
                    timing[k] = timing.get(k, 0.0) + dt_s
                timing["n"] = timing.get("n", 0.0) + 1
            global_step += 1

            if is_group_end:
                if accum_count > 0:
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(params, args.grad_clip))
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    accum_count = 0
                    opt_step += 1

                    if opt_step % args.log_every == 0 or opt_step == total_updates or (
                        args.max_steps and opt_step >= args.max_steps
                    ):
                        red = reduce_metrics(window)
                        sps = (global_step - start_global) / max(time.perf_counter() - started, 1e-9)
                        mem_gb = torch.cuda.max_memory_allocated(device) / 1024**3
                        row = {
                            "type": "train",
                            "epoch": epoch,
                            "opt_step": opt_step,
                            "global_step": global_step,
                            "lr": scheduler.get_last_lr()[0],
                            "grad_norm": grad_norm,
                            "samples_per_sec": sps,
                            "gpu_mem_gb": mem_gb,
                            **{f"train/{k}": v for k, v in red.items()},
                        }
                        print(
                            f"epoch={epoch} opt_step={opt_step}/{total_updates} "
                            f"loss={red.get('loss', float('nan')):.4f} "
                            f"ce={red.get('ce', float('nan')):.3f} tv={red.get('tv', float('nan')):.3f} "
                            f"eal={red.get('eal', float('nan')):.3f} "
                            f"accept_len={red.get('accept_len', float('nan')):.3f} "
                            f"lr={row['lr']:.2e} gnorm={grad_norm:.3f} "
                            f"sps={sps:.2f} mem={mem_gb:.2f}GB",
                            flush=True,
                        )
                        if args.profile_stages and timing.get("n", 0) > 0:
                            nt = timing["n"]
                            print(
                                f"  ms/sample target={1000 * timing['t_target'] / nt:.0f} "
                                f"draft_fwd={1000 * timing['t_draft_fwd'] / nt:.0f} "
                                f"draft_bwd={1000 * timing['t_draft_bwd'] / nt:.0f}",
                                flush=True,
                            )
                        log_jsonl(row)
                        window, timing = {}, {}

                    if args.eval_every and val_loader is not None and opt_step % args.eval_every == 0:
                        val_m = evaluate(model, extractor, val_loader, args, device)
                        print_metrics(f"step={opt_step} val", val_m)
                        log_jsonl({"type": "val", "epoch": epoch, "opt_step": opt_step, **val_m})

                    if args.max_steps and opt_step >= args.max_steps:
                        stop = True
                        break

        epoch_m = {f"train_epoch/{k}": v for k, v in reduce_metrics(epoch_sums).items()}
        val_m = evaluate(model, extractor, val_loader, args, device) if val_loader is not None else {}
        print_metrics(f"epoch={epoch} train", epoch_m)
        if val_m:
            print_metrics(f"epoch={epoch} val", val_m)
        rec = {"epoch": epoch, "opt_step": opt_step, **epoch_m, **val_m}
        history.append(rec)
        log_jsonl({"type": "epoch", **rec})

        info = {
            "variant": args.variant,
            "config": cfg.to_dict(),
            "epoch": epoch,
            "opt_step": opt_step,
            "metrics": val_m or epoch_m,
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        }
        if val_m and (best is None or val_m[select] > best[select]):
            best = {select: val_m[select], "val/loss": val_m["val/loss"], "epoch": epoch}
            save_checkpoint(args.output_dir / f"epoch_{epoch:02d}", model, info)
            save_checkpoint(args.output_dir / "best", model, info)
            print(f"epoch={epoch} new best: {select}={best[select]:.4f} val/loss={best['val/loss']:.4f}", flush=True)

        save_checkpoint(args.output_dir / "last", model, info)
        atomic_torch_save(
            args.output_dir / "last" / "trainer_state.pt",
            {
                "trainable": trainable_state(model),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch,
                "opt_step": opt_step,
                "global_step": global_step,
                "best": best,
                "history": history,
                "rng": {
                    "python": random.getstate(),
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all(),
                    "loader": generator.get_state(),
                },
            },
        )
        (args.output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        if stop:
            break


if __name__ == "__main__":
    main()
