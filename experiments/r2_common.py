"""Shared utilities for Round 2 LLG-Transformer GPU experiments."""
import math
import time
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_device():
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        torch.set_float32_matmul_precision("high")
        print(f"Using CUDA GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)")
        return dev
    return torch.device("cpu")


def load_tinyshakespeare():
    path = Path("tinyshakespeare.txt")
    if not path.exists():
        url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
        urllib.request.urlretrieve(url, path)
    text = path.read_text(encoding="utf-8")
    chars = sorted(list(set(text)))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    return data[:n], data[n:], len(chars), stoi, itos


def get_batch(train_data, val_data, split, batch_size, block_size, device):
    src = train_data if split == "train" else val_data
    ix = torch.randint(len(src) - block_size - 1, (batch_size,))
    x = torch.stack([src[i : i + block_size] for i in ix]).to(device)
    y = torch.stack([src[i + 1 : i + block_size + 1] for i in ix]).to(device)
    return x, y


def cayley_rotate(m: torch.Tensor, omega: torch.Tensor, dt: float) -> torch.Tensor:
    v = 0.5 * dt * omega
    v2 = (v * v).sum(dim=-1, keepdim=True)
    vm = (v * m).sum(dim=-1, keepdim=True)
    vx_m = torch.linalg.cross(v, m, dim=-1)
    return ((1.0 - v2) * m + 2.0 * vm * v + 2.0 * vx_m) / (1.0 + v2)


def llg_step(m, H, gamma, lam, dt=0.5, substeps=1, noise_std=0.0):
    orig_dtype = m.dtype
    m = m.float()
    H = H.float()
    if isinstance(gamma, torch.Tensor):
        gamma = gamma.float()
    if isinstance(lam, torch.Tensor):
        lam = lam.float()
    sub_dt = dt / substeps
    for _ in range(substeps):
        if noise_std > 0.0:
            H_eff = H + (noise_std / math.sqrt(sub_dt)) * torch.randn_like(H)
        else:
            H_eff = H
        omega1 = gamma * H_eff + lam * torch.linalg.cross(m, H_eff, dim=-1)
        m_mid = cayley_rotate(m, omega1, 0.5 * sub_dt)
        omega2 = gamma * H_eff + lam * torch.linalg.cross(m_mid, H_eff, dim=-1)
        m = cayley_rotate(m, omega2, sub_dt)
    return m.to(orig_dtype)


def ste_quantize(w: torch.Tensor, bits: int) -> torch.Tensor:
    """Straight-through estimator (STE) symmetric quantization for QAT."""
    if bits >= 32:
        return w
    if bits == 1:
        scale = w.detach().abs().mean().clamp(min=1e-6)
        w_q = torch.sign(w) * scale
        w_q = torch.where(w_q == 0, scale, w_q)
        return w + (w_q - w).detach()
    if bits == 2:
        # 2-bit asymmetric-friendly 4-level uniform quantizer {-1.5, -0.5, +0.5, +1.5} * delta
        # Avoids symmetric 2-bit collapsing medium weights to 0!
        amax = w.detach().abs().max().clamp(min=1e-6)
        delta = amax / 1.5
        q = torch.clamp(torch.floor(w / delta) + 0.5, -1.5, 1.5)
        w_q = q * delta
        return w + (w_q - w).detach()
    qmax = (1 << (bits - 1)) - 1
    scale = (w.detach().abs().max() / qmax).clamp(min=1e-6)
    w_q = torch.clamp(torch.round(w / scale), -qmax, qmax) * scale
    return w + (w_q - w).detach()


class QuantLinear(nn.Module):
    def __init__(self, in_f, out_f, bias=False, bits=32):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.bias = nn.Parameter(torch.zeros(out_f)) if bias else None
        self.bits = bits

    def forward(self, x, override_bits=None):
        b = self.bits if override_bits is None else override_bits
        w = ste_quantize(self.weight, b)
        return F.linear(x, w, self.bias)


class MLP(nn.Module):
    def __init__(self, d_model: int, mult: int = 4, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(d_model, mult * d_model)
        self.fc2 = nn.Linear(mult * d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.fc2(F.gelu(self.fc1(x))))


def count_params(model):
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def estimate_loss(model, train_data, val_data, device, batch_size=64, block_size=128, eval_iters=25, **fwd_kwargs):
    model.eval()
    out = {}
    for split in ["train", "val"]:
        losses = []
        for _ in range(eval_iters):
            xb, yb = get_batch(train_data, val_data, split, batch_size, block_size, device)
            _, loss = model(xb, yb, **fwd_kwargs)
            losses.append(loss.item())
        out[split] = float(np.mean(losses))
    model.train()
    return out


def train_model(
    model, name, train_data, val_data, device,
    max_iters=600, eval_interval=100, batch_size=64, block_size=128, lr=1e-3,
    train_noise_std=0.0, eval_noise_std=0.0,
):
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_iters, eta_min=lr * 0.1)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    hist = {"step": [], "train_loss": [], "val_loss": []}
    t0 = time.time()
    print(f"=== Training {name} ({count_params(model)/1e6:.2f}M params) ===")
    for step in range(max_iters + 1):
        if step % eval_interval == 0 or step == max_iters:
            losses = estimate_loss(
                model, train_data, val_data, device,
                batch_size=batch_size, block_size=block_size, eval_iters=20,
                noise_std=eval_noise_std,
            )
            hist["step"].append(step)
            hist["train_loss"].append(losses["train"])
            hist["val_loss"].append(losses["val"])
            print(f"  step {step:4d}/{max_iters} | train {losses['train']:.3f} | val {losses['val']:.3f} | {time.time()-t0:.1f}s")
            if step == max_iters:
                break
        xb, yb = get_batch(train_data, val_data, "train", batch_size, block_size, device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda" if use_amp else "cpu", dtype=amp_dtype, enabled=use_amp):
            _, loss = model(xb, yb, noise_std=train_noise_std)
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    return model, hist


@torch.no_grad()
def measure_depth_geometry(model, train_data, val_data, device, block_size=128, batch_size=16):
    model.eval()
    xb, _ = get_batch(train_data, val_data, "val", batch_size, block_size, device)
    _, _, hiddens = model(xb, return_hidden=True)
    mean_cos, eff_ranks = [], []
    for h in hiddens:
        hf = h.float()
        hn = F.normalize(hf, dim=-1)
        sim = torch.bmm(hn, hn.transpose(1, 2))
        T = sim.size(1)
        mask = ~torch.eye(T, dtype=torch.bool, device=sim.device)
        mean_cos.append(sim[:, mask].mean().item())
        s = torch.linalg.svdvals(hf)
        p = s / (s.sum(dim=-1, keepdim=True) + 1e-12)
        eff_ranks.append(torch.exp(-(p * torch.log(p + 1e-12)).sum(dim=-1)).mean().item())
    return {"mean_cos": mean_cos, "eff_rank": eff_ranks}
