"""Round 5: LLB (Landau-Lifshitz-Bloch) + Gated Spin-Torque + 3D Larmor-RoPE Showdown.
Apples-to-apples with Round 4B on WikiText-103 GPT-2 BPE (~20.5M params, ctx=256, 1500 steps = 12.3M tokens).

Tests whether upgrading our Round 4B All-LLG (224.2 ppl) with:
  1. 3D Larmor-RoPE (exact SO(3) magnetic precession positional encoding, zero pos_emb)
  2. Learnable per-head polynomial sharpening p_h (zero exp/softmax)
  3. SwiGLU-style multiplicative spin-torque inside H_loc (strictly through spin dynamics)
  4. Landau-Lifshitz-Bloch (LLB) bounded longitudinal relaxation (0 <= ||m|| <= 1, Bloch ball sparsity)
closes the gap to Round 4B's Modern Llama (RoPE + SwiGLU + RMSNorm: 162.8 ppl) while keeping
outlier suppression, low-bit quantization, and thermal noise immunity!
"""
import json
import math
import subprocess
import sys
import time
from pathlib import Path

for pkg in ("tiktoken", "datasets"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    torch.set_float32_matmul_precision("high")
    print(f"Using CUDA GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)")


# ==================== Exact Cayley LLG & Bloch-Ball LLB Integrators ====================
def cayley_rotate(m: torch.Tensor, omega: torch.Tensor, dt: float) -> torch.Tensor:
    v = 0.5 * dt * omega
    v2 = (v * v).sum(dim=-1, keepdim=True)
    vm = (v * m).sum(dim=-1, keepdim=True)
    vx_m = torch.linalg.cross(v, m, dim=-1)
    return ((1.0 - v2) * m + 2.0 * vm * v + 2.0 * vx_m) / (1.0 + v2)


def llg_direction_step(m_hat: torch.Tensor, H: torch.Tensor, gamma, lam, dt: float = 0.5, noise_std: float = 0.0):
    """Exact norm-preserving midpoint Cayley step for unit spin direction m_hat on S^2."""
    orig = m_hat.dtype
    m_hat = m_hat.float()
    H = H.float()
    gamma = gamma.float() if isinstance(gamma, torch.Tensor) else gamma
    lam = lam.float() if isinstance(lam, torch.Tensor) else lam
    H_eff = H + (noise_std / math.sqrt(dt)) * torch.randn_like(H) if noise_std > 0.0 else H
    w1 = gamma * H_eff + lam * torch.linalg.cross(m_hat, H_eff, dim=-1)
    m_mid = cayley_rotate(m_hat, w1, 0.5 * dt)
    w2 = gamma * H_eff + lam * torch.linalg.cross(m_mid, H_eff, dim=-1)
    m_next = cayley_rotate(m_hat, w2, dt)
    return m_next.to(orig), H_eff.to(orig)


def llb_step(
    m: torch.Tensor,
    H: torch.Tensor,
    gamma,
    lam_perp,
    alpha_par=None,
    beta_par=None,
    bias_par=None,
    dt: float = 0.5,
    noise_std: float = 0.0,
    use_llb: bool = True,
) -> torch.Tensor:
    """Operator-split Landau-Lifshitz-Bloch (LLB) integrator on the Bloch ball (0 <= ||m|| <= 1).
    When use_llb=False, reduces identically to strict unit-sphere LLG (||m|| = 1).
    """
    r = m.float().norm(dim=-1, keepdim=True).clamp(min=1e-6, max=1.0)
    m_hat = m.float() / r

    m_hat_next, H_eff = llg_direction_step(m_hat, H, gamma=gamma, lam=lam_perp, dt=dt, noise_std=noise_std)
    if not use_llb:
        return m_hat_next.to(m.dtype)

    # Longitudinal relaxation along effective field projection h_par = m_hat_next . H_eff
    h_par = (m_hat_next.float() * H_eff.float()).sum(dim=-1, keepdim=True)
    r_eq = torch.sigmoid(beta_par.float() * h_par + bias_par.float())  # strictly in (0, 1)
    a = torch.sigmoid(alpha_par.float())  # relaxation rate in (0, 1)
    r_next = (1.0 - a) * r + a * r_eq
    return (r_next * m_hat_next.float()).to(m.dtype)


# ==================== Quantization & Norms ====================
def ste_quantize(w: torch.Tensor, bits: int) -> torch.Tensor:
    if bits >= 32:
        return w
    if bits == 2:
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

    def forward(self, x):
        return F.linear(x, ste_quantize(self.weight, self.bits), self.bias)


def set_model_bits(model: nn.Module, bits: int):
    for mod in model.modules():
        if isinstance(mod, QuantLinear):
            mod.bits = bits


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.weight


# ==================== 3D Larmor-RoPE (SO(3) Magnetic Precession Positional Encoding) ====================
def precompute_larmor_rope(seq_len: int, head_spins: int, base: float = 10000.0, device=None):
    """Each 3D spin (mx, my, mz) in a head precesses around its local z-axis (external B0 field)
    at geometric Larmor frequency omega_s = base^(-s / head_spins).
    Exact SO(3) rotation preserving every 3D spin norm!
    """
    inv_freq = 1.0 / (base ** (torch.arange(0, head_spins, device=device).float() / head_spins))
    t = torch.arange(seq_len, device=device).float()
    angles = torch.outer(t, inv_freq)  # (T, head_spins)
    return torch.cos(angles), torch.sin(angles)


def apply_larmor_rope_3d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, H, T, head_dim) where head_dim = 3 * head_spins.
    Rotates each 3D spin (mx, my, mz) around z-axis by Larmor phase angle(t, s):
      mx' = mx cos - my sin
      my' = mx sin + my cos
      mz' = mz  (parallel to B0 axis — invariant!)
    """
    B, H, T, Dh = x.shape
    hs = Dh // 3
    s3 = x.view(B, H, T, hs, 3)
    c = cos[:T].view(1, 1, T, hs).to(x.dtype)
    s = sin[:T].view(1, 1, T, hs).to(x.dtype)
    mx, my, mz = s3[..., 0], s3[..., 1], s3[..., 2]
    nx = mx * c - my * s
    ny = mx * s + my * c
    return torch.stack([nx, ny, mz], dim=-1).view(B, H, T, Dh)


# ==================== Upgraded Spin Block: Larmor-RoPE + Learnable p_h + Gated Spin-Torque + LLB ====================
class UpgradedSpinBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        swiglu_hidden: int,
        use_llb: bool = True,
        bits: int = 32,
        dt: float = 0.5,
    ):
        super().__init__()
        assert d_model % (3 * n_heads) == 0
        self.d_model = d_model
        self.n_spins = d_model // 3
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_llb = use_llb
        self.dt = dt

        # Inter-token field with 3D Larmor-RoPE + learnable per-head exponent p_h + magnon decay
        self.qkv = QuantLinear(d_model, 3 * d_model, bias=False, bits=bits)
        self.proj = QuantLinear(d_model, d_model, bias=False, bits=bits)
        self.raw_decay = nn.Parameter(torch.linspace(-5.5, 0.0, n_heads))
        # Learnable sharpening exponent p_h = 1.0 + softplus(raw_power) in ~[1.5 .. 8.0] (zero exp/softmax!)
        init_p = torch.tensor([0.5, 1.5, 2.5, 3.5, 5.0, 7.0][:n_heads])
        self.raw_power = nn.Parameter(torch.log(torch.expm1(init_p)))

        self.H_bias = nn.Parameter(torch.zeros(1, 1, self.n_spins, 3))
        self.raw_lam = nn.Parameter(torch.full((1, 1, self.n_spins, 1), 0.55))
        signs = torch.sign(torch.randn(1, 1, self.n_spins, 1))
        signs[signs == 0] = 1.0
        self.gamma = nn.Parameter(1.2 * signs)

        # LLB longitudinal relaxation parameters (attention step)
        if use_llb:
            self.alpha_par1 = nn.Parameter(torch.full((1, 1, self.n_spins, 1), 0.0))  # sigmoid -> 0.5
            self.beta_par1 = nn.Parameter(torch.full((1, 1, self.n_spins, 1), 1.0))
            self.bias_par1 = nn.Parameter(torch.full((1, 1, self.n_spins, 1), 1.0))  # start near r~0.73

        # Intra-token multiplicative SwiGLU-style spin-torque field H_loc(m) — strictly evolved via LLG/LLB!
        self.sf_w12 = QuantLinear(d_model, 2 * swiglu_hidden, bias=False, bits=bits)
        self.sf_w3 = QuantLinear(swiglu_hidden, d_model, bias=False, bits=bits)
        self.raw_lam2 = nn.Parameter(torch.full((1, 1, self.n_spins, 1), 0.55))
        signs2 = torch.sign(torch.randn(1, 1, self.n_spins, 1))
        signs2[signs2 == 0] = 1.0
        self.gamma2 = nn.Parameter(1.2 * signs2)

        if use_llb:
            self.alpha_par2 = nn.Parameter(torch.full((1, 1, self.n_spins, 1), 0.0))
            self.beta_par2 = nn.Parameter(torch.full((1, 1, self.n_spins, 1), 1.0))
            self.bias_par2 = nn.Parameter(torch.full((1, 1, self.n_spins, 1), 1.0))

    def forward(self, m: torch.Tensor, l_cos: torch.Tensor, l_sin: torch.Tensor, noise_std: float = 0.0):
        # m: (B, T, S, 3), strictly inside Bloch ball (||m|| <= 1) or on S^2 (||m|| = 1)
        B, T, S, _ = m.shape
        D = self.d_model
        mf = m.view(B, T, D)

        q, k, v = self.qkv(mf).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # Normalize Q/K and apply exact 3D Larmor-RoPE precession!
        q = apply_larmor_rope_3d(F.normalize(q, dim=-1), l_cos, l_sin)
        k = apply_larmor_rope_3d(F.normalize(k, dim=-1), l_cos, l_sin)

        pos = torch.arange(T, device=m.device, dtype=torch.float32)
        dist = (pos[:, None] - pos[None, :]).clamp(min=0)
        causal = torch.tril(torch.ones(T, T, device=m.device, dtype=torch.float32))
        rates = F.softplus(self.raw_decay).view(1, self.n_heads, 1, 1)
        decay = torch.exp(-rates * dist.view(1, 1, T, T)) * causal.view(1, 1, T, T)

        # Learnable polynomial spin sharpening (zero softmax!)
        # sim in [0, 1], clamped slightly above 0 for smooth gradient of sim^p
        sim = (0.5 * (1.0 + torch.matmul(q.float(), k.float().transpose(-2, -1)))).clamp(min=1e-5)
        powers = (1.0 + F.softplus(self.raw_power)).view(1, self.n_heads, 1, 1)
        scores = (sim ** powers) * decay
        w = (scores / (scores.sum(dim=-1, keepdim=True) + 1e-6)).to(v.dtype)

        H_attn = self.proj(torch.matmul(w, v).transpose(1, 2).contiguous().view(B, T, D))
        H_eff = H_attn.view(B, T, S, 3) + self.H_bias

        m = llb_step(
            m, H_eff, gamma=self.gamma, lam_perp=F.softplus(self.raw_lam),
            alpha_par=self.alpha_par1 if self.use_llb else None,
            beta_par=self.beta_par1 if self.use_llb else None,
            bias_par=self.bias_par1 if self.use_llb else None,
            dt=self.dt, noise_std=noise_std, use_llb=self.use_llb,
        )

        # Intra-token SwiGLU-style multiplicative spin-torque field inside LLG/LLB!
        x1, x2 = self.sf_w12(m.view(B, T, D)).chunk(2, dim=-1)
        H_loc = self.sf_w3(F.silu(x1) * x2).view(B, T, S, 3)

        m = llb_step(
            m, H_loc, gamma=self.gamma2, lam_perp=F.softplus(self.raw_lam2),
            alpha_par=self.alpha_par2 if self.use_llb else None,
            beta_par=self.beta_par2 if self.use_llb else None,
            bias_par=self.bias_par2 if self.use_llb else None,
            dt=self.dt, noise_std=noise_std, use_llb=self.use_llb,
        )
        return m


class UpgradedSpinLM(nn.Module):
    def __init__(self, vocab_size, block_size, d_model, n_heads, n_layers, use_llb=True, bits=32):
        super().__init__()
        self.block_size = block_size
        self.d_model = d_model
        self.n_spins = d_model // 3
        self.use_llb = use_llb

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        # ZERO pos_emb table! 3D Larmor-RoPE handles all relative positional geometry!

        swiglu_h = int(round((8.0 / 3.0) * d_model / 16) * 16)
        self.blocks = nn.ModuleList([
            UpgradedSpinBlock(d_model, n_heads, swiglu_hidden=swiglu_h, use_llb=use_llb, bits=bits)
            for _ in range(n_layers)
        ])

        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight-tied, identical to Round 4B!

        l_cos, l_sin = precompute_larmor_rope(block_size, (d_model // n_heads) // 3)
        self.register_buffer("larmor_cos", l_cos, persistent=False)
        self.register_buffer("larmor_sin", l_sin, persistent=False)

    def forward(self, idx, targets=None, noise_std=0.0, return_stats=False):
        B, T = idx.shape
        x0 = self.tok_emb(idx).view(B, T, self.n_spins, 3)
        if self.use_llb:
            # Map initial embeddings smoothly inside Bloch ball (||m|| in (0, 1))
            r0 = torch.tanh(x0.float().norm(dim=-1, keepdim=True) * 2.0 + 0.5).to(x0.dtype)
            m = r0 * F.normalize(x0, dim=-1, eps=1e-6)
        else:
            m = F.normalize(x0, dim=-1, eps=1e-6)

        act_max, act_rms, radii = [], [], []
        for blk in self.blocks:
            m = blk(m, self.larmor_cos, self.larmor_sin, noise_std=noise_std)
            if return_stats:
                mf = m.detach().float()
                act_max.append(mf.abs().max().item())
                act_rms.append(mf.pow(2).mean().sqrt().item())
                radii.append(mf.norm(dim=-1).mean().item())

        logits = self.lm_head(self.norm_f(m.view(B, T, self.d_model)))
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        if return_stats:
            s_act = float(np.mean([mx / max(rm, 1e-6) for mx, rm in zip(act_max, act_rms)]))
            return logits, loss, {"S_act": s_act, "mean_radius": float(np.mean(radii)), "layer_radii": [round(r, 3) for r in radii]}
        return logits, loss


def count_params(m):
    return sum(p.numel() for p in m.parameters())


# ==================== Data Setup (EXACT match to Round 4B!) ====================
enc = tiktoken.get_encoding("gpt2")
BPE_VOCAB = enc.n_vocab  # 50,257
print("Loading WikiText-103 via Hugging Face datasets...")
ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")


def tokenize_split(split_texts, max_tokens=None):
    chunks, total = [], 0
    for txt in split_texts:
        if not txt or txt.isspace():
            continue
        ids = enc.encode_ordinary(txt)
        if ids:
            chunks.extend(ids)
            total += len(ids)
            if max_tokens is not None and total >= max_tokens:
                break
    return torch.tensor(chunks, dtype=torch.int32)


t_tok = time.time()
train_bpe = tokenize_split(ds["train"]["text"], max_tokens=15_000_000)
val_bpe = tokenize_split(ds["validation"]["text"], max_tokens=None)
print(f"Tokenized in {time.time()-t_tok:.1f}s | train={len(train_bpe):,} | val={len(val_bpe):,}")

BLOCK = 256
BS = 32
STEPS_BPE = 1500
D_MODEL = 288   # 96 3D spins, 6 heads -> 16 spins/head
N_HEADS = 6
N_LAYERS = 6


def get_bpe_batch(split):
    src = train_bpe if split == "train" else val_bpe
    ix = torch.randint(len(src) - BLOCK - 1, (BS,))
    x = torch.stack([src[i : i + BLOCK] for i in ix]).long().to(device)
    y = torch.stack([src[i + 1 : i + BLOCK + 1] for i in ix]).long().to(device)
    return x, y


@torch.no_grad()
def eval_bpe(model, n_batches=30, noise_std=0.0):
    model.eval()
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    losses = []
    for _ in range(n_batches):
        x, y = get_bpe_batch("val")
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            _, loss = model(x, y, noise_std=noise_std)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def train_model(model, name, steps=STEPS_BPE, lr=6e-4, qat_from_step=None, qat_noise=0.20):
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    warmup = 100
    def lr_fn(s):
        if s < warmup:
            return (s + 1) / warmup
        prog = (s - warmup) / max(steps - warmup, 1)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    hist = {"step": [], "val_loss": [], "val_ppl": []}
    t0 = time.time()
    print(f"=== Round 5 Training {name} ({count_params(model)/1e6:.2f}M params) ===")
    qat_active = False
    for step in range(steps + 1):
        if qat_from_step is not None and step == qat_from_step and not qat_active:
            print(f"  [step {step}] Switching to 2-bit STE QAT + σ={qat_noise} thermal sLLB noise!")
            set_model_bits(model, 2)
            qat_active = True

        if step % 250 == 0 or step == steps:
            vl = eval_bpe(model, n_batches=25, noise_std=(qat_noise if qat_active else 0.0))
            hist["step"].append(step)
            hist["val_loss"].append(vl)
            hist["val_ppl"].append(math.exp(min(vl, 20.0)))
            elapsed = time.time() - t0
            tok_s = (step * BS * BLOCK) / max(elapsed, 1e-3)
            print(f"  step {step:4d}/{steps} | val loss {vl:.3f} (ppl {math.exp(min(vl,20)):6.1f}) | {elapsed:5.1f}s ({tok_s/1e3:5.1f}k tok/s)")
            if step == steps:
                break

        x, y = get_bpe_batch("train")
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            _, loss = model(x, y, noise_std=(qat_noise if qat_active else 0.0))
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

    wall = time.time() - t0
    return model, hist, wall, (steps * BS * BLOCK) / wall


configs = [
    ("5A. LLG + Larmor-RoPE + SwiGLU-SpinTorque (S^2)", dict(use_llb=False), None),
    ("5B. LLB Bloch-Ball + Larmor-RoPE + SwiGLU-SpinTorque", dict(use_llb=True), None),
    ("5C. LLB Bloch-Ball -> 2-bit + Noisy sLLB (QAT@1200)", dict(use_llb=True), 1200),
]

models, hists, summary = {}, {}, {}
for name, cfg, qat_step in configs:
    torch.manual_seed(42)
    m = UpgradedSpinLM(BPE_VOCAB, BLOCK, D_MODEL, N_HEADS, N_LAYERS, **cfg)
    m, h, wall, tok_s = train_model(m, name, steps=STEPS_BPE, lr=6e-4, qat_from_step=qat_step, qat_noise=0.20)
    models[name] = m
    hists[name] = h

    vl_clean = eval_bpe(m, n_batches=40, noise_std=0.0)
    vl_noisy = eval_bpe(m, n_batches=40, noise_std=0.25)
    with torch.no_grad():
        xb, _ = get_bpe_batch("val")
        _, _, stats = m(xb, return_stats=True)
    # Inspect learned per-head polynomial exponents p_h
    learned_p = [round((1.0 + F.softplus(b.raw_power)).mean().item(), 2) for b in m.blocks]
    summary[name] = {
        "params_M": round(count_params(m) / 1e6, 2),
        "val_loss_clean": round(vl_clean, 4),
        "val_ppl_clean": round(math.exp(vl_clean), 2),
        "val_loss_noisy025": round(vl_noisy, 4),
        "val_ppl_noisy025": round(math.exp(vl_noisy), 2),
        "S_act": round(stats["S_act"], 2),
        "mean_radius": round(stats["mean_radius"], 3),
        "layer_radii": stats["layer_radii"],
        "learned_mean_p_per_layer": learned_p,
        "wall_s": round(wall, 1),
        "k_tok_per_s": round(tok_s / 1e3, 1),
    }
    print(f"FINAL {name}: {summary[name]}")


# Sample generation from 5B (LLB Bloch-Ball)
@torch.no_grad()
def gen_bpe(model, prompt="The Landau-Lifshitz-Bloch equation describes", max_new=60, temp=0.8, noise_std=0.0):
    model.eval()
    ids = torch.tensor([enc.encode_ordinary(prompt)], dtype=torch.long, device=device)
    for _ in range(max_new):
        logits, _ = model(ids[:, -BLOCK:], noise_std=noise_std)
        probs = F.softmax(logits[:, -1, :].float() / temp, dim=-1)
        nxt = torch.multinomial(probs, 1)
        ids = torch.cat([ids, nxt], dim=1)
    return enc.decode(ids[0].tolist())


print("\n--- Sample: 5B LLB Bloch-Ball + Larmor-RoPE + SwiGLU-SpinTorque ---")
print(gen_bpe(models["5B. LLB Bloch-Ball + Larmor-RoPE + SwiGLU-SpinTorque"]))
print("\n--- Sample: 5C LLB 2-bit + σ=0.20 Thermal Noise ---")
print(gen_bpe(models["5C. LLB Bloch-Ball -> 2-bit + Noisy sLLB (QAT@1200)"], noise_std=0.20))

# Reference scores from Round 4B (identical dataset, vocab, ctx, params, steps)
R4_REFS = {
    "R4 Llama (RoPE+SwiGLU)": (162.77, None),
    "R4 Quartic-LLG+SwiGLU": (183.43, 255.49),
    "R4 All-LLG (tanh, no RoPE)": (224.22, 424.56),
}

fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4))
for name, h in hists.items():
    axes[0].plot(h["step"][1:], h["val_ppl"][1:], marker="o", label=name)
axes[0].axhline(162.77, color="tab:blue", linestyle="--", alpha=0.8, label="Round 4B Modern Llama (162.8 ppl)")
axes[0].axhline(183.43, color="tab:orange", linestyle=":", alpha=0.8, label="Round 4B Quartic-LLG+SwiGLU (183.4 ppl)")
axes[0].axhline(224.22, color="gray", linestyle="-.", alpha=0.7, label="Round 4B All-LLG Baseline (224.2 ppl)")
axes[0].set_title("Exp 5-1: Closing the Gap to Modern Llama on WikiText-103 BPE (~20.5M)")
axes[0].set_xlabel("Training step")
axes[0].set_ylabel("Validation Perplexity (lower is better)")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3)

all_labels = [
    "R4 Modern\nLlama",
    "R4 All-LLG\n(tanh)",
    "5A LLG+RoPE\n+GatedTq",
    "5B LLB Ball\n+RoPE+Gated",
    "5C LLB Ball\n2-bit+sLLB",
]
p_clean = [
    162.77,
    224.22,
    summary["5A. LLG + Larmor-RoPE + SwiGLU-SpinTorque (S^2)"]["val_ppl_clean"],
    summary["5B. LLB Bloch-Ball + Larmor-RoPE + SwiGLU-SpinTorque"]["val_ppl_clean"],
    summary["5C. LLB Bloch-Ball -> 2-bit + Noisy sLLB (QAT@1200)"]["val_ppl_clean"],
]
p_noisy = [
    None,
    424.56,
    summary["5A. LLG + Larmor-RoPE + SwiGLU-SpinTorque (S^2)"]["val_ppl_noisy025"],
    summary["5B. LLB Bloch-Ball + Larmor-RoPE + SwiGLU-SpinTorque"]["val_ppl_noisy025"],
    summary["5C. LLB Bloch-Ball -> 2-bit + Noisy sLLB (QAT@1200)"]["val_ppl_noisy025"],
]
xp = np.arange(len(all_labels))
w = 0.35
axes[1].bar(xp - w/2, p_clean, width=w, label="Clean (σ=0.0)")
axes[1].bar(xp[1:] + w/2, [v for v in p_noisy[1:]], width=w, label="Thermal noise (σ=0.25)")
axes[1].set_xticks(xp)
axes[1].set_xticklabels(all_labels, fontsize=8.5)
axes[1].set_title("Exp 5-2: Round 4 vs Round 5 Final BPE Perplexity")
axes[1].set_ylabel("Validation Perplexity (lower is better)")
axes[1].legend()
axes[1].grid(axis="y", alpha=0.3)
for i, (pc, pn) in enumerate(zip(p_clean, p_noisy)):
    axes[1].text(i - w/2, pc + 2.0, f"{pc:.1f}", ha="center", va="bottom", fontsize=8)
    if pn is not None:
        axes[1].text(i + w/2, pn + 2.0, f"{pn:.1f}", ha="center", va="bottom", fontsize=8)

plt.tight_layout()
plt.savefig("r5_llb_showdown.png", dpi=150, bbox_inches="tight")
plt.close()

Path("r5_results.json").write_text(json.dumps(summary, indent=2))
print("DONE_R5")
