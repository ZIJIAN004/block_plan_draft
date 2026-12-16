"""White-box gate over the Markov head: exact top-8 pruning bound, a small learned gate, and gate-guided slot weights."""
import torch

NEW_FEATS = ("m=z1-z2", "z1-z5", "p1", "H16", "d1", "gap8", "gap8>0", "slack8", "slack", "nu=|W1[prev]|", "S_hat")


class MicroGate(torch.nn.Module):
    def __init__(self, in_dim, hidden_dim=32):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.LayerNorm(in_dim), torch.nn.Linear(in_dim, hidden_dim),
                                       torch.nn.SiLU(), torch.nn.Linear(hidden_dim, 1))
        torch.nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def make_x(f, mu, sd, block_size, slot=None, eye=None):
    """standardised features + slot one-hot. f: [..., N, F] if slot is None, else [..., F]."""
    x = (f.float() - mu) / sd
    oh = torch.eye(block_size, device=x.device) if eye is None else eye
    oh = oh.expand(*x.shape[:-2], block_size, block_size) if slot is None else oh[slot].expand(*x.shape[:-1], block_size)
    return torch.cat([x, oh], -1)


class WhiteBoxGate:
    """frozen MicroGate plus its feature normalisation, loaded from a gate checkpoint."""

    def __init__(self, gate, mu, sd, block_size, device, train_prev="y"):
        self.gate = gate.to(device).eval().requires_grad_(False)
        self.mu, self.sd = mu.to(device), sd.to(device)
        self.block_size = block_size
        self.eye = torch.eye(block_size, dtype=torch.float32, device=device)
        self.train_prev = train_prev

    @classmethod
    def from_ckpt(cls, path, block_size, device):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        hidden_dim, in_dim = ckpt["state"]["net.1.weight"].shape
        mu = ckpt["mu"].float()
        sd = ckpt["sd"].float().clamp_min(1e-6)
        if not (mu.ndim == 1 and mu.numel() == len(NEW_FEATS) and in_dim == mu.numel() + block_size):
            raise ValueError(f"gate ckpt {path}: in_dim={in_dim}, mu shape={tuple(mu.shape)}, block_size={block_size}")
        gate = MicroGate(in_dim, hidden_dim)
        gate.load_state_dict(ckpt["state"])
        return cls(gate, mu, sd, block_size, device, ckpt.get("train_prev", "y"))

    def logit(self, f11, slot=None):
        return self.gate(make_x(f11, self.mu, self.sd, self.block_size, slot, self.eye))


@torch.no_grad()
def compute_mumax(markov_head, chunk=1024, bf16_round=False):
    """mumax[x] = max_v W1[x] . W2[v], float32 [V] on the head's device."""
    w1 = markov_head.markov_w1.weight.detach().float()
    w2 = markov_head.markov_w2.weight.detach().float()
    if bf16_round:
        w1, w2 = w1.to(torch.bfloat16).float(), w2.to(torch.bfloat16).float()
    return torch.cat([(w1[s:s + chunk] @ w2.T).max(-1).values for s in range(0, w1.shape[0], chunk)])


def head_tensors(markov_head):
    w1 = markov_head.markov_w1.weight.detach().float()
    w2 = markov_head.markov_w2.weight.detach().float()
    return w1, w2, w2.mean(0)


def base_stats(base):
    """base: [..., V] float32 backbone logits."""
    if base.shape[-1] < 16:
        raise ValueError(f"base_stats needs vocab >= 16, got {base.shape[-1]}")
    z16, i16 = base.topk(16, -1)
    lse = base.logsumexp(-1)
    q16 = z16.softmax(-1)
    p1 = (z16[..., 0] - lse).exp()
    st = torch.stack([z16[..., 0] - z16[..., 1], z16[..., 0] - z16[..., 4], p1,
                      -(q16 * q16.clamp_min(1e-12).log()).sum(-1)], -1)
    return dict(st=st, z=z16, i=i16, lse=lse)


def probe8(bs, prev, w1, w2, w2m, mumax):
    """top-8 probe: 10 features (S_hat appended by caller), slack, gap8, slack8, p_hat, top-8 winner."""
    u = w1[prev]
    z, i = bs["z"], bs["i"]
    d = (w2[i[..., :8]] * u.unsqueeze(-2)).sum(-1)
    s = z[..., :8] + d
    mu = mumax[prev]
    slack = z[..., 1] + mu - s[..., 0]
    gap8 = s[..., 1:].max(-1).values - s[..., 0]
    slack8 = z[..., 8] + mu - s[..., 0]
    dbar = (u * w2m).sum(-1)
    p = (z[..., :8] - bs["lse"].unsqueeze(-1)).exp()
    w = p * (d - dbar.unsqueeze(-1)).clamp(max=60).exp()
    pt = w.max(-1).values / ((1 - p.sum(-1)).clamp_min(0) + w.sum(-1)).clamp_min(1e-12)
    phat = torch.maximum(bs["st"][..., 2], pt)
    f10 = torch.cat([bs["st"], torch.stack([d[..., 0], gap8, (gap8 > 0).float(), slack8, slack, u.norm(dim=-1)], -1)], -1)
    win = i[..., :8].gather(-1, s.argmax(dim=-1, keepdim=True)).squeeze(-1)
    return f10, slack, gap8, slack8, phat, win


def feasible(slack, gap8, slack8, eps=0.0):
    """False only where the bound proves the full-head argmax is the top-8 winner."""
    return ~((slack <= -eps) | ((gap8 <= -eps) & (slack8 <= -eps)))


def survival(phat):
    """S_k = prod_{j<k} p_hat_j along the last dim."""
    return torch.cat([torch.ones_like(phat[..., :1]), phat[..., :-1].cumprod(-1)], -1)


def _alive(toks, y, valid):
    ok = (toks == y) & valid
    return torch.cat([torch.ones_like(ok[:, :1]), ok.long().cumprod(1)[:, :-1].bool()], 1), ok


@torch.no_grad()
def tsg_parallel(wbg, markov_head, mumax, base, prev, valid, y=None, eps=0.0, logit_thr=0.0):
    """all slots at once with a given prev [B, N] (teacher-forced). base: [B, N, V]."""
    base = base.float()
    w1, w2, w2m = head_tensors(markov_head)
    bs = base_stats(base)
    f10, slack, gap8, slack8, phat, win = probe8(bs, prev, w1, w2, w2m, mumax)
    feas = feasible(slack, gap8, slack8, eps)
    shat = survival(phat)
    g_logit = wbg.logit(torch.cat([f10, shat.unsqueeze(-1)], -1))
    on = (g_logit > logit_thr) & valid & feas
    pruned = ~feas & valid
    toks = torch.where(pruned, win, base.argmax(-1))
    if on.any():
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=base.is_cuda):
            toks = toks.clone()
            toks[on] = (base[on] + markov_head(prev[on]).float()).argmax(-1)
    alive = _alive(toks, y, valid)[0] if y is not None else None
    return dict(feas=feas, g_logit=g_logit, on=on, toks=toks, alive=alive, shat=shat, pruned=pruned, win=win)


def gate_fix_weights(wbg, ref_head, mumax, base, prev, y, valid, *, select="gate", gate_mode="soft",
                     survival_mode="alive", keep=0.0, eps=0.0, logit_thr=0.0):
    """per-slot loss weights [B, N] float32 from the gate on the reference head."""
    p = tsg_parallel(wbg, ref_head, mumax, base, prev, valid, y=y, eps=eps, logit_thr=logit_thr)
    if gate_mode == "soft":
        gw = p["feas"].float() * torch.sigmoid(p["g_logit"] - logit_thr)
    elif gate_mode == "hard":
        gw = p["on"].float()
    else:
        raise ValueError(f"unknown gate_mode {gate_mode}")
    if select == "gate_bbwrong":
        gw = gw * (base.argmax(-1) != y).float()
    elif select != "gate":
        raise ValueError(f"unknown gate select {select}")
    w = gw + keep * (1 - gw)
    if survival_mode == "none":
        sw = 1.0
    elif survival_mode == "alive":
        sw = p["alive"].float()
    elif survival_mode == "shat":
        sw = p["shat"]
    else:
        raise ValueError(f"unknown survival_mode {survival_mode}")
    return (valid.float() * sw * w).float()


@torch.no_grad()
def tsg_walk(wbg, markov_head, mumax, base, anchor_tok, valid, y, *, eps=0.0, logit_thr=0.0, walk_tau=0.0):
    """left-to-right drafting: prune by the bound, open the full head where the gate fires."""
    base = base.float()
    w1, w2, w2m = head_tensors(markov_head)
    bs = base_stats(base)
    bt = base.argmax(-1)
    B, N = bt.shape
    dev = base.device
    prev = anchor_tok
    S = torch.ones(B, device=dev)
    calls, flips, depth, chain = (torch.zeros(B, dtype=torch.long, device=dev) for _ in range(4))
    prev_flip = torch.zeros(B, dtype=torch.bool, device=dev)
    toks, opens, prunes, feas_l, logits = [], [], [], [], []
    for k in range(N):
        bk = {key: v[:, k] for key, v in bs.items()}
        f10, slack, gap8, slack8, phat, win = probe8(bk, prev, w1, w2, w2m, mumax)
        g = wbg.logit(torch.cat([f10, S[:, None]], -1), slot=k)
        fs = feasible(slack, gap8, slack8, eps)
        on = (g > logit_thr) & valid[:, k] & fs
        if walk_tau > 0:
            on &= S > walk_tau
        t = bt[:, k].clone()
        prm = ~fs & valid[:, k]
        t[prm] = win[prm]
        if on.any():
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=base.is_cuda):
                t[on] = (base[on, k] + markov_head(prev[on]).float()).argmax(-1)
        flip = on & (t != bt[:, k])
        calls += on.long()
        flips += flip.long()
        chain = torch.where(on, torch.where(prev_flip, chain + 1, torch.ones_like(chain)), torch.zeros_like(chain))
        depth = torch.maximum(depth, chain)
        prev_flip = flip
        toks.append(t); opens.append(on); prunes.append(prm); feas_l.append(fs); logits.append(g)
        S = S * phat
        prev = t
    toks, on = torch.stack(toks, 1), torch.stack(opens, 1)
    alive, ok = _alive(toks, y, valid)
    return dict(acc=ok.long().cumprod(1).sum().item(), calls=calls.sum().item(),
                pruned=torch.stack(prunes, 1).sum().item(), valid=valid.sum().item(),
                flips=flips.sum().item(), depth=depth.sum().item(), open_dead=(on & ~alive).sum().item(),
                toks=toks, alive=alive, feas=torch.stack(feas_l, 1), g_logit=torch.stack(logits, 1))


def w2_anchor_loss(w2, w2_init):
    return 0.5 * (w2.float() - w2_init.float()).pow(2).sum() / w2.shape[1]
