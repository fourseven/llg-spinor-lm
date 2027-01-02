"""9B. TinyShakespeare, R2B's 16 attention-only layers, tied and untied."""

import math
import time

import torch
import torch.nn.functional as F
from torch import nn

from experiments.r2_common import llg_step, load_tinyshakespeare
from llg_spinor.spin_d1 import mobius_step, zeeman_cap

D, HEADS, DEPTH = 192, 4, 16
CONFIG = {
    "width": D,
    "heads": HEADS,
    "depth": DEPTH,
    "seed": 42,
    "batch": 64,
    "context": 128,
    "steps": 700,
    "train_split": 0.9,
    "lr": 0.0012,
    "dt": 0.35,
    "weight_decay": 0.01,
    "optimizer": "AdamW (0.9,0.999), cosine to 10%, clip 1",
    "data_seed": 12345,
    "val_batches": 20,
    "probe_batch": 16,
    "radius": 0.5,
    "spin_field_scale": 3 / math.sqrt(D),
}


class Layer(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.proj = nn.Linear(D, D, bias=False)
        if mode == "llg":
            self.bias = nn.Parameter(torch.zeros(D // 3, 3))
            self.lam = nn.Parameter(torch.full((D // 3, 1), 0.55))
            self.gamma = nn.Parameter(torch.randn(D // 3, 1).sign() * 1.5)
        if mode == "post":
            self.norm = nn.RMSNorm(D, eps=1e-6)

    def forward(self, x, anchor):
        b, t, _ = x.shape
        if self.mode == "llg":
            m = F.normalize(x.view(b, t, -1, 3), dim=-1, eps=1e-6)
            z = m.flatten(2)
        else:
            z = x if self.mode == "post" else x * math.sqrt(D)
        q, k, v = [a.view(b, t, HEADS, -1).transpose(1, 2) for a in self.qkv(z).chunk(3, -1)]
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        h = self.proj(a.transpose(1, 2).reshape(b, t, D)).float()
        if self.mode == "post":
            return self.norm(x + h)
        if self.mode == "llg":
            return llg_step(
                m, h.view_as(m) + self.bias, self.gamma, F.softplus(self.lam), dt=0.35
            ).flatten(2)
        y = mobius_step(x, h * CONFIG["spin_field_scale"])
        return zeeman_cap(y, anchor) if self.mode == "cap" else y


class DepthLM(nn.Module):
    def __init__(self, vocab, tied, mode):
        super().__init__()
        self.token = nn.Embedding(vocab, D)
        self.pos = nn.Embedding(128, D)
        self.layers = nn.ModuleList(Layer(mode) for _ in range(1 if tied else DEPTH))
        self.readout = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, vocab, bias=False))
        self.mode = mode

    def forward(self, idx, targets, probe=False):
        x = self.token(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        anchor = F.normalize(x, dim=-1)
        if self.mode in ("spin", "cap"):
            x = anchor
        states = [x] if probe else None
        for i in range(DEPTH):
            x = self.layers[i % len(self.layers)](x, anchor)
            if probe:
                states.append(x)
        loss = F.cross_entropy(self.readout(x).flatten(0, 1), targets.flatten())
        return (loss, states) if probe else loss


def geometry(model, x, y):
    loss, states = model(x, y, probe=True)
    grads = torch.autograd.grad(loss, states)
    stats = {"rank": [], "cosine": [], "grad_norm": []}
    for h, g in zip(states, grads):
        h = h.detach().float().cpu()
        s = torch.linalg.svdvals(h)
        p = s / s.sum(-1, keepdim=True)
        stats["rank"].append((-(p * (p + 1e-12).log()).sum(-1)).exp().mean().item())
        n = F.normalize(h, dim=-1)
        mask = ~torch.eye(h.size(1), dtype=torch.bool)
        stats["cosine"].append((n @ n.mT)[:, mask].mean().item())
        stats["grad_norm"].append(g.norm().item())
    return stats


def batches(src, starts, length=128):
    seq = src[starts[:, None] + torch.arange(length + 1)]
    return seq[:, :-1], seq[:, 1:]


def run(device, save, steps=700, completed=()):
    train, val, vocab, _, _ = load_tinyshakespeare()
    rng = torch.Generator().manual_seed(12345)
    train_ix = torch.randint(len(train) - 129, (steps, 64), generator=rng)
    val_ix = torch.randint(len(val) - 129, (20, 64), generator=rng)

    def batch(data, idx):
        return tuple(t.to(device) for t in batches(data, idx))

    valid = [batch(val, ix) for ix in val_ix]
    probe = batch(val, val_ix[0, :16])
    for tied in (True, False):
        for mode in ("post", "llg", "spin", "cap"):
            torch.manual_seed(42)
            key = ("loop_" if tied else "deep_") + mode
            if key in completed:
                continue
            model = DepthLM(vocab, tied, mode).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=0.0012, weight_decay=0.01)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00012)
            scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
            r = {
                "params": sum(p.numel() for p in model.parameters()),
                "vocab": vocab,
                "validation": [],
                "train_ce": [],
                "grad_norm": [],
                "skipped": [],
                "steps": steps,
            }
            start = time.monotonic()
            for i in range(steps + 1):
                if i % 100 == 0 or i == steps:
                    model.eval()
                    with torch.no_grad():
                        ce = torch.stack([model(x, y) for x, y in valid]).mean().item()
                    r["validation"].append({"step": i, "ce": ce, "ppl": math.exp(ce)})
                    print(key, i, ce, round(time.monotonic() - start, 1), flush=True)
                    if i == steps:
                        r["depth"] = geometry(model, *probe)
                        break
                    model.train()
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                    loss = model(*batch(train, train_ix[i]))
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
                r["train_ce"].append(loss.item())
                r["grad_norm"].append(norm if math.isfinite(norm) else None)
                if not math.isfinite(norm):
                    r["skipped"].append(i)
                scaler.step(opt)
                scaler.update()
                sched.step()
            r["wall_s"] = time.monotonic() - start
            save(key, r)
