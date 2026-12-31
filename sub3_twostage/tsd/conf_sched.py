"""How many drafted tokens to verify: confidence heads, their calibration, and the prefix scheduler. Plain PyTorch.

A block drafts N tokens, of which the target accepts the first L* (0..N). A step that sends a prefix of length l for
verification yields tau = 1 + min(L*, l) tokens: the accepted draft tokens and one token of the target itself.
Every head predicts the prefix survival q_i = P(L* >= i+1), i = 0..N-1, which is what the scheduler consumes.

  DSparkConfidenceHead  the baseline (arXiv 2607.05147, eq. 7): one linear layer per slot on [h_i; W1[prev_i]] gives the
                        chance that slot i is accepted if all before it are; q is the running product
  GlobalSurvivalHead    all slots attend to each other, over the features of the pruned Markov walk
                        (bench.prune.chain.PRUNE_FEATS) and optionally h and W1[prev]; trained on q itself.
                        Greedy drafting has fixed the whole block by then, so looking ahead leaks nothing.
  PruneBlockMLPHead     the light main head: one MLP over the pruning features of the whole block, no attention
  PruneLinearHead       one linear layer on the pruning features of a slot, shared by all slots: what the features alone
                        are worth

All give step logits eta_i with q_i = prod_{j<=i} sigmoid(eta_j / T_j); ``fit_sts`` fits the temperatures T.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .heads import unit_rms

FEAT_MODES = ("prune_only", "prune_w1", "prune_h", "prune_h_w1", "h_w1_only")
MONOTONE_MODES = ("hazard", "pmf")
DSPARK_LABEL_MODES = ("greedy_01", "tv_soft")
CONF_KEY = "confidence_head.proj."
TEMPS_KEY = "confidence_head_temperatures"      # our addition to config.json; other readers ignore it


def slot_weights(n: int, gamma: float, device=None) -> torch.Tensor:
    """exp(-i / gamma) for slots 0..n-1; all 1 when gamma <= 0."""
    i = torch.arange(n, device=device, dtype=torch.float32)
    return torch.exp(-i / gamma) if gamma > 0 else torch.ones_like(i)


class _CalibratedHead(nn.Module):
    """The per-slot temperatures and the checkpoint format shared by all heads. uses_* name the inputs a head takes."""

    arch: str
    config: dict
    uses_h: bool
    uses_w1: bool
    uses_prune: bool

    def set_temperatures(self, temps: torch.Tensor) -> None:
        temps = torch.as_tensor(temps, dtype=torch.float32)
        if temps.shape != self.temperatures.shape or not (torch.isfinite(temps) & (temps > 0)).all():
            raise ValueError(f"need {self.temperatures.numel()} positive finite temperatures, got {temps.tolist()}")
        self.temperatures.copy_(temps)

    def to_ckpt_dict(self, extra: dict | None = None) -> dict:
        state = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}
        return {**(extra or {}), "arch": self.arch, "config": dict(self.config), "state": state}

    @classmethod
    def from_ckpt_dict(cls, ckpt: dict, device: str | torch.device = "cpu"):
        if ckpt["arch"] != cls.arch:
            raise ValueError(f"checkpoint is a {ckpt['arch']} head, not {cls.arch}")
        head = cls(**ckpt["config"])
        head.load_state_dict(ckpt["state"])
        return head.to(device).eval()


class _PruneNormHead(_CalibratedHead):
    """A head whose buffers prune_mu and prune_sd standardise the pruning features."""

    def set_prune_norm(self, mu: torch.Tensor, sd: torch.Tensor) -> None:
        self.prune_mu.copy_(mu)
        self.prune_sd.copy_(torch.where(sd > 1e-6, sd, torch.ones_like(sd)))    # a constant feature is only centred


def _survival(eta: torch.Tensor, temperatures: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(log q, q) of the step logits eta [B, N]: both non-increasing, q in (0, 1)."""
    log_q = F.logsigmoid(eta / temperatures).cumsum(-1)
    # exp stays a normal float32 below 1; cummin because exp itself need not be monotone to the last bit
    return log_q, log_q.clamp(-80.0, -2.0 ** -23).exp().cummin(-1).values


# ------------------------------------------------------------------------------------------------ Part 1: DSpark


class DSparkConfidenceHead(_CalibratedHead):
    arch = "dspark"
    uses_h, uses_w1, uses_prune = True, True, False

    def __init__(self, hidden_size: int, markov_rank: int, block_size: int, bias: bool = False) -> None:
        super().__init__()
        self.config = dict(hidden_size=hidden_size, markov_rank=markov_rank, block_size=block_size, bias=bias)
        self.proj = nn.Linear(hidden_size + markov_rank, 1, bias=bias)
        self.register_buffer("temperatures", torch.ones(block_size))

    def raw_logits(self, h: torch.Tensor, w1_prev: torch.Tensor) -> torch.Tensor:
        """h [B, N, H] (final-norm backbone states), w1_prev [B, N, r] -> uncalibrated step logits [B, N]."""
        return self.proj(torch.cat([h.float(), w1_prev.float()], -1)).squeeze(-1)

    def calibrated_conf(self, h: torch.Tensor, w1_prev: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.raw_logits(h, w1_prev) / self.temperatures)

    def prefix_survival(self, h: torch.Tensor, w1_prev: torch.Tensor) -> torch.Tensor:
        return self.calibrated_conf(h, w1_prev).cumprod(-1)

    @classmethod
    def from_dspark_safetensors(cls, draft_dir: str | Path, device="cpu") -> "DSparkConfidenceHead":
        """The head stored in a draft directory, released or written by ``export_dspark_with_confidence_head``."""
        from safetensors import safe_open
        cfg = json.loads((Path(draft_dir) / "config.json").read_text())
        with safe_open(str(Path(draft_dir) / "model.safetensors"), "pt") as f:
            state = {k[len(CONF_KEY):]: f.get_tensor(k).float() for k in f.keys() if k.startswith(CONF_KEY)}
        if "weight" not in state:
            raise ValueError(f"{draft_dir} has no {CONF_KEY}weight")
        head = cls(cfg["hidden_size"], cfg["markov_rank"], cfg["block_size"], bias="bias" in state)
        head.proj.load_state_dict(state)
        if TEMPS_KEY in cfg:
            head.set_temperatures(cfg[TEMPS_KEY])
        return head.to(device).eval()


def export_dspark_with_confidence_head(draft_dir: str | Path, conf_head: DSparkConfidenceHead, out_dir: str | Path,
                                       dtype=torch.bfloat16) -> None:
    """The draft of ``draft_dir`` with ``conf_head`` in place of any confidence head it had. The temperatures have no
    place in the DSpark layout: they go to config.json, where only ``from_dspark_safetensors`` looks for them.
    Note: upstream vLLM expects ``bias=False`` (only ``confidence_head.proj.weight``)."""
    from safetensors.torch import load_file, save_file
    draft_dir, out_dir = Path(draft_dir), Path(out_dir)
    if draft_dir.resolve() == out_dir.resolve():
        raise ValueError("out_dir must differ from draft_dir")
    cfg = json.loads((draft_dir / "config.json").read_text())
    for k in ("hidden_size", "markov_rank", "block_size"):
        if cfg[k] != conf_head.config[k]:
            raise ValueError(f"{k}: the draft has {cfg[k]}, the confidence head {conf_head.config[k]}")
    state = {k: v for k, v in load_file(str(draft_dir / "model.safetensors")).items()
             if not k.startswith("confidence_head.")}
    state.update({CONF_KEY + k: v for k, v in conf_head.proj.state_dict().items()})
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().to("cpu", dtype).contiguous() for k, v in state.items()}, str(out_dir / "model.safetensors"))
    cfg.update({"enable_confidence_head": True, TEMPS_KEY: conf_head.temperatures.tolist()})
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")


def dspark_conf_loss(logits: torch.Tensor, c_star: torch.Tensor, mask: torch.Tensor, gamma: float) -> torch.Tensor:
    """BCE against c* in [0, 1], averaged over the masked slots with weights exp(-i / gamma) (eq. 11)."""
    on = mask > 0                               # zeros in, zero weight: what stands in the other slots cannot matter
    bce = F.binary_cross_entropy_with_logits(torch.where(on, logits.float(), 0.0), torch.where(on, c_star.float(), 0.0),
                                             reduction="none")
    w = slot_weights(logits.shape[1], gamma, logits.device) * mask.float()
    return (bce * w).sum() / w.sum().clamp_min(1e-6)


# ------------------------------------------------------------------------------------------------ Part 2: global head


class GlobalSurvivalHead(_PruneNormHead):
    arch = "global"

    def __init__(self, block_size: int, feat_mode: str = "prune_only", monotone_mode: str = "hazard",
                 prune_dim: int = 20, hidden_size: int = 2560, markov_rank: int = 256, d_model: int = 64, d_h: int = 64,
                 d_w: int = 32, n_layers: int = 2, n_heads: int = 4, ffn_dim: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        if feat_mode not in FEAT_MODES or monotone_mode not in MONOTONE_MODES:
            raise ValueError(f"unknown feat_mode {feat_mode} or monotone_mode {monotone_mode}")
        self.config = dict(block_size=block_size, feat_mode=feat_mode, monotone_mode=monotone_mode, prune_dim=prune_dim,
                           hidden_size=hidden_size, markov_rank=markov_rank, d_model=d_model, d_h=d_h, d_w=d_w,
                           n_layers=n_layers, n_heads=n_heads, ffn_dim=ffn_dim, dropout=dropout)
        self.uses_prune = feat_mode != "h_w1_only"
        self.uses_h = feat_mode in ("prune_h", "prune_h_w1", "h_w1_only")
        self.uses_w1 = feat_mode in ("prune_w1", "prune_h_w1", "h_w1_only")
        self.register_buffer("prune_mu", torch.zeros(prune_dim))
        self.register_buffer("prune_sd", torch.ones(prune_dim))
        self.register_buffer("temperatures", torch.ones(block_size))
        width = prune_dim * self.uses_prune + d_h * self.uses_h + d_w * self.uses_w1
        if self.uses_h:
            self.h_proj = nn.Linear(hidden_size, d_h, bias=False)
            nn.init.normal_(self.h_proj.weight, std=hidden_size ** -0.5)
        if self.uses_w1:
            self.w_proj = nn.Linear(markov_rank, d_w, bias=False)
            nn.init.normal_(self.w_proj.weight, std=markov_rank ** -0.5)
        self.embed = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, d_model), nn.SiLU())
        self.slot_emb = nn.Embedding(block_size, d_model)
        nn.init.normal_(self.slot_emb.weight, std=0.02)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model, n_heads, ffn_dim, dropout, F.silu, batch_first=True, norm_first=True),
            n_layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False)
        self.out_proj = nn.Linear(d_model, 1)
        if monotone_mode == "pmf":
            self.full_proj = nn.Linear(d_model, 1)      # the logit of "all N accepted", from the block mean

    def forward_step_logits(self, prune_feats: torch.Tensor | None = None, h: torch.Tensor | None = None,
                            w1_prev: torch.Tensor | None = None) -> dict[str, torch.Tensor | None]:
        """prune_feats [B, N, 20], h [B, N, H], w1_prev [B, N, r]; those the feat_mode does not use are ignored.

        hazard_logits [B, N]    step logits eta before the temperatures
        log_survival  [B, N]    log q with the temperatures, non-increasing
        survival      [B, N]    q in (0, 1), non-increasing
        pmf_logits    [B, N+1]  logits of L* = 0..N (pmf mode, else None)
        """
        parts = []
        for name, used, x in (("prune_feats", self.uses_prune, prune_feats), ("h", self.uses_h, h),
                              ("w1_prev", self.uses_w1, w1_prev)):
            if used and x is None:
                raise ValueError(f"feat_mode {self.config['feat_mode']} needs {name}")
        if self.uses_prune:
            parts.append((prune_feats.float() - self.prune_mu) / self.prune_sd)
        if self.uses_h:
            parts.append(self.h_proj(unit_rms(h)))
        if self.uses_w1:
            parts.append(self.w_proj(unit_rms(w1_prev)))
        u = self.encoder(self.embed(torch.cat(parts, -1)) + self.slot_emb.weight)
        eta, pmf = self.out_proj(u).squeeze(-1), None
        if self.config["monotone_mode"] == "pmf":
            pmf = torch.cat([eta, self.full_proj(u.mean(1))], -1)
            # logit(q_i / q_{i-1}) = log P(L* > i) - log P(L* = i): the normaliser cancels and nothing is subtracted
            # from 1, so this is finite wherever the logits are. The clamp only bounds what is saturated anyway.
            eta = (_log_tail(pmf)[:, 1:] - pmf[:, :-1]).clamp(-100.0, 100.0)
        log_q, q = _survival(eta, self.temperatures)
        return dict(hazard_logits=eta, log_survival=log_q, survival=q, pmf_logits=pmf)

    def prefix_survival(self, prune_feats: torch.Tensor | None = None, h: torch.Tensor | None = None,
                        w1_prev: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward_step_logits(prune_feats, h, w1_prev)["survival"]


def _log_tail(logits: torch.Tensor) -> torch.Tensor:
    """log sum_{k >= i} exp(logits_k) for every i along the last dim."""
    return logits.flip(-1).logcumsumexp(-1).flip(-1)


# ------------------------------------------------------------------------------------------------ Part 3: light heads


class _PruneOnlyHead(_PruneNormHead):
    """Step logits from the standardised pruning features alone. feat_slice keeps the first so many of them: 6 leaves
    those of the backbone's own logits (m12..H16), what is known before the Markov walk. Subclasses give ``_eta``."""

    uses_h, uses_w1, uses_prune = False, False, True

    def __init__(self, block_size: int, prune_dim: int, feat_slice: int | None) -> None:
        super().__init__()
        self.eff_dim = prune_dim if feat_slice is None else feat_slice
        if block_size < 1 or not 1 <= self.eff_dim <= prune_dim:
            raise ValueError(f"need block_size >= 1 and 1 <= feat_slice <= prune_dim, got block_size {block_size}, "
                             f"feat_slice {feat_slice}, prune_dim {prune_dim}")
        self.register_buffer("prune_mu", torch.zeros(prune_dim))
        self.register_buffer("prune_sd", torch.ones(prune_dim))
        self.register_buffer("temperatures", torch.ones(block_size))

    def _eta(self, x: torch.Tensor) -> torch.Tensor:
        """[B, N, eff_dim] -> uncalibrated step logits [B, N]."""
        raise NotImplementedError

    def forward_step_logits(self, prune_feats: torch.Tensor) -> dict[str, torch.Tensor | None]:
        """prune_feats [B, N, prune_dim] -> the dict of ``GlobalSurvivalHead.forward_step_logits``, pmf_logits None."""
        eta = self._eta(((prune_feats.float() - self.prune_mu) / self.prune_sd)[..., :self.eff_dim])
        log_q, q = _survival(eta, self.temperatures)
        return dict(hazard_logits=eta, log_survival=log_q, survival=q, pmf_logits=None)

    def prefix_survival(self, prune_feats: torch.Tensor) -> torch.Tensor:
        return self.forward_step_logits(prune_feats)["survival"]


class PruneLinearHead(_PruneOnlyHead):
    """eta_i = w . x_i + b with one w and b for all slots: 21 parameters on the 20 features."""

    arch = "prune_linear"

    def __init__(self, block_size: int, prune_dim: int = 20, feat_slice: int | None = None) -> None:
        super().__init__(block_size, prune_dim, feat_slice)
        self.config = dict(block_size=block_size, prune_dim=prune_dim, feat_slice=feat_slice)
        self.proj = nn.Linear(self.eff_dim, 1)

    def _eta(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).squeeze(-1)


class PruneBlockMLPHead(_PruneOnlyHead):
    """An MLP from the features of the whole block to its N step logits, so every slot sees every other one. Static
    shapes and no attention, which suits a CUDA graph. 35,463 parameters for 7 slots of 20 features."""

    arch = "block_mlp"

    def __init__(self, block_size: int, prune_dim: int = 20, hidden_dim: int = 128, n_hidden: int = 2,
                 dropout: float = 0.0, feat_slice: int | None = None) -> None:
        super().__init__(block_size, prune_dim, feat_slice)
        if n_hidden < 1 or hidden_dim < 1 or not 0 <= dropout < 1:
            raise ValueError(f"need n_hidden >= 1, hidden_dim >= 1 and 0 <= dropout < 1, got {n_hidden}, {hidden_dim}, "
                             f"{dropout}")
        self.config = dict(block_size=block_size, prune_dim=prune_dim, hidden_dim=hidden_dim, n_hidden=n_hidden,
                           dropout=dropout, feat_slice=feat_slice)
        layers, width = [], block_size * self.eff_dim
        for _ in range(n_hidden):
            layers += [nn.Linear(width, hidden_dim), nn.SiLU()] + ([nn.Dropout(dropout)] if dropout > 0 else [])
            width = hidden_dim
        self.mlp = nn.Sequential(*layers, nn.Linear(width, block_size))

    def _eta(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x.flatten(1))


# ------------------------------------------------------------------------------------------------ survival loss


def global_survival_loss(out: dict[str, torch.Tensor], z_surv: torch.Tensor, valid: torch.Tensor, gamma: float = 0.0,
                         nll_weight: float = 0.0, utility_weight: float = 0.0,
                         cost_grid: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8),
                         utility_temp: float = 0.05) -> tuple[torch.Tensor, dict[str, float]]:
    """BCE of the prefix survival over the valid slots, plus
    nll_weight * NLL of the stopping length (pmf mode only; without pmf_logits there is no such term). A block whose
      valid slots all survive but end before slot N says only L* >= #valid (right-censored);
    utility_weight * regret of admitting slot i with sigmoid((q_i - cost) / utility_temp) instead of knowing whether it
      survives, where an admitted slot earns 1[survives] - cost; averaged over cost_grid."""
    valid = valid.bool()
    z = (z_surv.bool() & valid).float()
    w = slot_weights(z.shape[1], gamma, z.device) * valid
    total = w.sum().clamp_min(1e-6)
    log_q = torch.where(valid, out["log_survival"], -1.0)
    # log(1 - q); clamp at -1e-15 keeps log(0) finite while preserving negative-sample gradients up to eta ~ 34.5
    log_dead = torch.log(-torch.expm1(log_q.clamp(max=-1e-15)))
    loss = bce = -((z * log_q + (1 - z) * log_dead) * w).sum() / total
    metrics = {"bce": bce.item()}
    if nll_weight > 0 and out.get("pmf_logits") is not None:
        n_valid, l_star = valid.sum(1), z.cumprod(1).sum(1).long()
        log_pi = out["pmf_logits"].log_softmax(-1)
        stopped = log_pi.gather(1, l_star[:, None])[:, 0]
        censored = _log_tail(log_pi).gather(1, n_valid[:, None])[:, 0]      # = log pi_N for a complete block
        seen = n_valid > 0
        nll = -(torch.where(l_star < n_valid, stopped, censored) * seen).sum() / seen.sum().clamp_min(1)
        loss = loss + nll_weight * nll
        metrics["nll"] = nll.item()
    if utility_weight > 0:
        cost = torch.tensor(cost_grid, device=z.device).view(-1, 1, 1)
        gain = z - cost
        admit = torch.sigmoid((log_q.exp() - cost) / utility_temp)
        regret = (((gain.clamp_min(0) - admit * gain).mean(0)) * w).sum() / total
        loss = loss + utility_weight * regret
        metrics["utility_regret"] = regret.item()
    metrics["loss"] = loss.item()
    return loss, metrics


# ------------------------------------------------------------------------------------------------ calibration, metrics


def _ece(p: torch.Tensor, y: torch.Tensor, n_bins: int) -> torch.Tensor:
    """Equal-width-bin ECE of each row of p [G, M] against y [M]."""
    p = p.double()
    bins = (p * n_bins).long().clamp(0, n_bins - 1)
    gap = torch.zeros(p.shape[0], n_bins, dtype=torch.float64, device=p.device).scatter_add_(1, bins, p - y.double())
    return gap.abs().sum(1) / max(p.shape[1], 1)


def compute_ece(probs: torch.Tensor, targets: torch.Tensor, n_bins: int = 15) -> float:
    """0 for empty input."""
    return _ece(probs.reshape(1, -1), targets.reshape(-1), n_bins).item()


def compute_auroc(scores: torch.Tensor, targets: torch.Tensor) -> float:
    """P(a random positive scores above a random negative), ties count half; 0.5 when one class is absent."""
    y = targets.reshape(-1).bool()
    n_pos, n_neg = y.sum().item(), (~y).sum().item()
    if not n_pos or not n_neg:
        return 0.5
    _, group, count = torch.unique(scores.reshape(-1).double(), return_inverse=True, return_counts=True)
    rank = count.cumsum(0).double() - (count.double() - 1) / 2                 # the mean 1-based rank of each tie group
    return ((rank[group][y].sum().item() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def compute_survival_metrics(survival: torch.Tensor, z_surv: torch.Tensor, valid: torch.Tensor, n_bins: int = 15) -> dict:
    """ECE / AUROC / Brier / NLL of q against 1[L* >= i+1], per slot over its valid blocks, and their mean over the slots
    (AUROC: over the slots where both outcomes occur; elsewhere it is reported as 0.5, see pos_rate)."""
    keys = ("n", "pos_rate", "ece", "auroc", "brier", "nll")
    per_slot = {k: [] for k in keys}
    for i in range(survival.shape[1]):
        on = valid[:, i].bool()
        p, y = survival[on, i].double(), z_surv[on, i].double()
        n = max(p.numel(), 1)
        c = p.clamp(1e-7, 1 - 1e-7)
        row = (p.numel(), y.sum().item() / n, compute_ece(p, y, n_bins), compute_auroc(p, y),
               (p - y).pow(2).sum().item() / n, -(y * c.log() + (1 - y) * torch.log1p(-c)).sum().item() / n)
        for k, v in zip(keys, row):
            per_slot[k].append(v)
    seen = [i for i, n in enumerate(per_slot["n"]) if n]
    both = [i for i in seen if 0 < per_slot["pos_rate"][i] < 1]
    macro = {k: sum(per_slot[k][i] for i in seen) / max(len(seen), 1) for k in ("ece", "brier", "nll")}
    macro["auroc"] = sum(per_slot["auroc"][i] for i in both) / len(both) if both else 0.5
    return dict(per_slot=per_slot, macro=macro)


@torch.no_grad()
def fit_sts(hazard_logits: torch.Tensor, z_surv: torch.Tensor, valid: torch.Tensor, n_bins: int = 15,
            t_min: float = 0.05, t_max: float = 20.0, grid_size: int = 201) -> tuple[torch.Tensor, dict]:
    """Sequential temperature scaling (DSpark sec. 3.2.1). Left to right, T_i minimises the ECE of
    q_i = q_{i-1} * sigmoid(eta_i / T_i) with the calibrated q_{i-1} held fixed: a log grid that contains 1, then 41
    points between the neighbours of its best. Ties go to the T closest to 1. A slot without data keeps T = 1."""
    eta, n = hazard_logits.double(), hazard_logits.shape[1]
    grid = torch.logspace(math.log10(t_min), math.log10(t_max), grid_size, dtype=torch.float64)
    grid = torch.cat([grid[(grid.log().abs() > 1e-9)], torch.ones(1, dtype=torch.float64)]).sort().values
    q, raw = (torch.ones(len(eta), dtype=torch.float64, device=eta.device) for _ in range(2))
    temps, diag = torch.ones(n), dict(n=[], ece_raw=[], ece_calibrated=[])

    def scan(ts, before, x, y):
        step = max(1, 20_000_000 // max(len(x), 1))             # rows of the ECE table per pass, bounds the memory
        ts = ts.to(x.device)
        return torch.cat([_ece(before * torch.sigmoid(x / t[:, None]), y, n_bins) for t in ts.split(step)]).cpu()

    def best(ts, ece):
        near = torch.where(ece <= ece.min() + 1e-12, ts.log().abs(), math.inf)
        return near.argmin().item()

    for i in range(n):
        on = valid[:, i].bool()
        x, y, before = eta[on, i], z_surv[on, i].double(), q[on]
        raw = raw * torch.sigmoid(eta[:, i])
        ece = torch.zeros(1)
        if len(x):
            ece = scan(grid, before, x, y)
            k = best(grid, ece)
            lo, hi = grid[max(k - 1, 0)].item(), grid[min(k + 1, len(grid) - 1)].item()
            fine = torch.cat([torch.logspace(math.log10(lo), math.log10(hi), 41, dtype=torch.float64), grid[k:k + 1]])
            ece = scan(fine, before, x, y)
            k = best(fine, ece)
            temps[i], ece = fine[k], ece[k]
        q = q * torch.sigmoid(eta[:, i] / temps[i].item())
        diag["n"].append(len(x))
        diag["ece_raw"].append(compute_ece(raw[on], y, n_bins))
        diag["ece_calibrated"].append(ece.item())
    return temps, diag


# ------------------------------------------------------------------------------------------------ scheduler


class SPSProfile:
    """Engine steps per millisecond as a function of the tokens verified in the step (each request's anchor included)."""

    def __init__(self, step_ms) -> None:
        self._step_ms = step_ms

    def step_ms(self, batch_tokens: int) -> float:
        if batch_tokens < 1:
            raise ValueError(f"a step has at least one token, not {batch_tokens}")
        ms = float(self._step_ms(int(batch_tokens)))
        if not (math.isfinite(ms) and ms > 0):
            raise ValueError(f"step time {ms} ms at {batch_tokens} tokens")
        return ms

    def sps(self, batch_tokens: int) -> float:
        return 1.0 / self.step_ms(batch_tokens)

    @classmethod
    def from_table(cls, table: dict[int, float], unit: str = "steps_per_ms") -> "SPSProfile":
        """Measured points {tokens: value} in steps_per_ms, steps_per_s or ms_per_step. In between, the step time is
        interpolated linearly; below the first point it is constant, past the last it goes on with the last slope."""
        to_ms = {"steps_per_ms": lambda v: 1.0 / v, "steps_per_s": lambda v: 1000.0 / v, "ms_per_step": float}
        if unit not in to_ms:
            raise ValueError(f"unknown unit {unit}")
        if not table or min(table) < 1 or not all(math.isfinite(v) and v > 0 for v in table.values()):
            raise ValueError("the table needs positive values at token counts >= 1")
        ms = {int(k): to_ms[unit](v) for k, v in table.items()}
        xs = sorted(ms)

        def step_ms(b: int) -> float:
            if b in ms or b < xs[0] or len(xs) == 1:
                return ms.get(b, ms[xs[0]])
            if b > xs[-1]:
                x0, x1 = xs[-2:]
                return ms[x1] + max(ms[x1] - ms[x0], 0.0) / (x1 - x0) * (b - x1)
            x1 = next(x for x in xs if x > b)
            x0 = xs[xs.index(x1) - 1]
            return ms[x0] + (ms[x1] - ms[x0]) * (b - x0) / (x1 - x0)
        return cls(step_ms)

    @classmethod
    def roofline(cls, t_base_ms: float = 8.0, t_tok_ms: float = 0.06, b_knee: int = 16, tile_size: int = 1,
                 t_tile_ms: float = 0.0) -> "SPSProfile":
        """t_base up to b_knee tokens, then t_tok more per token, and t_tile more for every tile begun after the first."""
        if tile_size < 1:
            raise ValueError(f"tile_size must be >= 1, got {tile_size}")
        return cls(lambda b: t_base_ms + t_tok_ms * max(0, b - b_knee) + t_tile_ms * ((b - 1) // tile_size))


SPS_PRESETS = {"roofline_default": SPSProfile.roofline(),
               "jagged_tile16": SPSProfile.roofline(t_tok_ms=0.02, tile_size=16, t_tile_ms=1.0)}


def sps_curve(profile: SPSProfile, r: int, n: int) -> torch.Tensor:
    """SPS(r + k) for k = 0..r*n admitted draft tokens."""
    return torch.tensor([profile.sps(r + k) for k in range(r * n + 1)], dtype=torch.float64)


def _fill(room: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Hand out k [G] tokens to the requests in order, at most room [G, R] each."""
    return (k[:, None] - (room.cumsum(1) - room)).clamp_min(0).minimum(room)


def schedule_batches(survival: torch.Tensor, sps: torch.Tensor, early_stop: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """``schedule_prefix_lengths`` for G steps at once: survival [G, R, N], sps from ``sps_curve`` ->
    lengths [G, R] and the expected tokens per ms after k = 0..R*N admissions [G, R*N+1]."""
    g, r, n = survival.shape
    a = survival.double()
    if not ((a >= 0) & (a <= 1)).all() or (a[..., 1:] > a[..., :-1]).any():
        raise ValueError("survival must be in [0, 1] and non-increasing along the block")
    # Admission order: by survival, equal ones by (slot, request). Flattened slot-major, a stable sort does that, and
    # no slot can come before an earlier one of its own request.
    a, order = a.transpose(1, 2).flatten(1).sort(dim=1, descending=True, stable=True)
    theta = (r + torch.cat([a.new_zeros(g, 1), a.cumsum(1)], 1)) * sps.to(a.device)
    if early_stop:                              # up to the first admission that does not raise theta
        k = (theta[:, 1:] > theta[:, :-1]).long().cumprod(1).sum(1)
    else:                                       # the smallest of the best k
        k = (theta == theta.max(1, keepdim=True).values).long().argmax(1)
    admitted = (torch.arange(r * n, device=a.device) < k[:, None]).long()
    return torch.zeros(g, r, dtype=torch.long, device=a.device).scatter_add_(1, order % r, admitted), theta


def oracle_batches(l_star: torch.Tensor, n: int, sps: torch.Tensor) -> torch.Tensor:
    """``oracle_schedule_prefix_lengths`` for G steps at once: l_star [G, R] -> lengths [G, R]."""
    r, l_star = l_star.shape[1], l_star.long()
    total = l_star.sum(1, keepdim=True)
    k = torch.arange(r * n + 1, device=l_star.device)
    theta = (r + torch.minimum(k, total)) * sps.to(l_star.device)
    k = (theta == theta.max(1, keepdim=True).values).long().argmax(1)
    useful = _fill(l_star, k)
    return useful + _fill(n - l_star, k - useful.sum(1))


def realized(lengths: torch.Tensor, l_star: torch.Tensor, sps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokens produced [G] and steps per ms [G] of G steps with these lengths [G, R]."""
    tokens = (1 + torch.minimum(lengths, l_star.long())).sum(1)
    return tokens, sps.to(lengths.device)[lengths.sum(1)]


def _stats(lengths: torch.Tensor, tokens: float, sps: torch.Tensor, **extra) -> dict[str, float]:
    k = int(lengths.sum())
    rate = sps[k].item()
    return dict(draft_tokens=float(k), batch_tokens=float(lengths.numel() + k), step_ms=1.0 / rate, sps=rate,
                tokens=float(tokens), tokens_per_ms=float(tokens) * rate, **extra)


def schedule_prefix_lengths(survival_probs: torch.Tensor, sps_profile: SPSProfile, *,
                            early_stop: bool = True) -> tuple[torch.Tensor, dict[str, float]]:
    """DSpark Algorithm 1. survival_probs [R, N] -> verification length of each request [R] (0..N), and what is expected
    of the step. Slots are admitted by falling survival while (R + sum of admitted survival) * SPS(R + #admitted) rises.
    With early_stop=False the whole admission order is scanned for the best stop, across local dips of the curve."""
    r, n = survival_probs.shape
    sps = sps_curve(sps_profile, r, n)
    lengths, theta = schedule_batches(survival_probs[None], sps, early_stop)
    lengths, k = lengths[0], int(lengths.sum())
    return lengths, _stats(lengths, theta[0, k].item() / sps[k].item(), sps, tokens_per_ms_at_zero=theta[0, 0].item())


def oracle_schedule_prefix_lengths(true_accept_lens: torch.Tensor, block_size: int,
                                   sps_profile: SPSProfile) -> tuple[torch.Tensor, dict[str, float]]:
    """The best lengths [R] when every L* [R] is known: no choice of lengths gives the step more tokens per ms.
    Only the number k of draft tokens matters, and the first sum(L*) of them can all be accepted ones, so every k is
    tried. Wherever SPS does not rise with the load the best k is at most sum(L*) and no length exceeds its L*; on a
    curve that does rise somewhere (a noisy measured table) rejected tokens may be added to reach the faster step."""
    r = len(true_accept_lens)
    if not ((true_accept_lens >= 0) & (true_accept_lens <= block_size)).all():
        raise ValueError(f"accepted lengths must be in 0..{block_size}")
    sps = sps_curve(sps_profile, r, block_size)
    lengths = oracle_batches(true_accept_lens[None], block_size, sps)
    tokens, _ = realized(lengths, true_accept_lens[None], sps)
    return lengths[0], _stats(lengths[0], tokens.item(), sps)


def truncate_draft_blocks(draft_toks: torch.Tensor, lengths: torch.Tensor,
                          pad_id: int = -1) -> tuple[list[torch.Tensor], torch.Tensor]:
    """The first lengths[r] tokens of each block: as slices, and as [R, N] padded with pad_id."""
    keep = torch.arange(draft_toks.shape[1], device=draft_toks.device) < lengths[:, None]
    return [t[:k] for t, k in zip(draft_toks, lengths.tolist())], draft_toks.masked_fill(~keep, pad_id)
