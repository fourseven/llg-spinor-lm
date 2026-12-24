"""Round 7: Three High-Signal Head-to-Head Showdowns Using Fused Triton SU(2) Kernels.

Uses `triton_su2.py` (2.39x faster training, 53% less VRAM, 81x less T=2048 attention VRAM)
to test the three regimes where Complex SU(2) Spinor geometry can genuinely BEAT Modern Llama
even on digital hardware:

  Exp 7A — Extreme Weight + Activation Quantization (FP16 -> W8A8 -> W4A8 -> W4A4 -> W2A4 + QAT):
           6B (Triton SU(2) + Fast 3-Tier, S_act = 2.00) vs 6C (Modern Llama + Fast 3-Tier, S_act = 8.38)
           on WikiText-103 BPE (20.57M neural / 28.96M total, 1500 steps).
  Exp 7B — Zero-Shot Context Length Extrapolation (ctx = 256 -> 512 -> 1024 -> 2048):
           Evaluates the exact ctx=256-trained 6B and 6C checkpoints zero-shot (no YaRN/finetuning)
           on 2x, 4x, and 8x longer WikiText-103 sequences (both full and tail-half PPL).
  Exp 7C — Looped Contracting Attractor & Depth Extrapolation (K = 6 -> 12 -> 24 -> 48):
           Trains weight-tied 1-block Complex SU(2) vs weight-tied Modern Llama (looped K_train=6)
           on Multi-Hop Pointer Chasing (1..4 hops train; 4-hop ID & 6-hop OOD eval) and unrolls
           up to K=48 steps at test time, measuring accuracy, loss stability, and Lyapunov contraction.
"""
import copy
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

try:
    from llg_spinor.triton_su2 import (
    
        HAS_TRITON,
        fast_episodic_copy_add,
        triton_su2_quartic_attn,
        triton_su2_spinor_step,
    )
except ImportError:
    from triton_su2 import (
    
        HAS_TRITON,
        fast_episodic_copy_add,
        triton_su2_quartic_attn,
        triton_su2_spinor_step,
    )

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    torch.set_float32_matmul_precision("high")
    print(f"GPU: {torch.cuda.get_device_name(0)} | Triton enabled: {HAS_TRITON}")


# ==================== Quantization Primitives (STE Per-Channel W & Per-Tensor A) ====================
def fake_quant_weight(w: torch.Tensor, bits: int) -> torch.Tensor:
    if bits >= 16:
        return w
    wf = w.float()
    if bits == 2:
        # Ternary / 2-bit symmetric {-1, 0, +1} with optimal 1.5*mean(|w|) scale per out-channel
        scale = (1.5 * wf.abs().mean(dim=-1, keepdim=True)).clamp(min=1e-6)
        q = (wf / scale).round().clamp(-1.0, 1.0) * scale
    else:
        qmax = (1 << (bits - 1)) - 1
        scale = (wf.abs().amax(dim=-1, keepdim=True) / qmax).clamp(min=1e-6)
        q = (wf / scale).round().clamp(-qmax, qmax) * scale
    return (wf + (q - wf).detach()).to(w.dtype)


def fake_quant_act(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Symmetric per-tensor activation quantization (where activation outliers S_act hurt most!)."""
    if bits >= 16:
        return x
    xf = x.float()
    qmax = (1 << (bits - 1)) - 1
    # Per-token absmax (strictly causal: depends only on features at (b, t), zero cross-position/batch leakage!)
    scale = (xf.abs().amax(dim=-1, keepdim=True) / qmax).clamp(min=1e-6)
    q = (xf / scale).round().clamp(-qmax, qmax) * scale
    return (xf + (q - xf).detach()).to(x.dtype)


class QLinear(nn.Linear):
    """Drop-in Linear supporting runtime (w_bits, a_bits) switching for post-hoc & QAT eval."""
    def __init__(self, in_features, out_features, bias=False):
        super().__init__(in_features, out_features, bias=bias)
        self.w_bits = 16
        self.a_bits = 16

    def forward(self, x):
        xq = fake_quant_act(x, self.a_bits)
        wq = fake_quant_weight(self.weight, self.w_bits)
        return F.linear(xq, wq, self.bias)


def set_quant_mode(model: nn.Module, w_bits: int, a_bits: int):
    for m in model.modules():
        if isinstance(m, QLinear):
            m.w_bits = w_bits
            m.a_bits = a_bits


# ==================== RoPE, Norms & Fast 3-Tier Memory ====================
def precompute_rope_2d(seq_len: int, n_pairs: int, base: float = 10000.0, device=None):
    inv_freq = 1.0 / (base ** (torch.arange(0, n_pairs, device=device).float() / n_pairs))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_su2_spinor_rope(x, cos, sin):
    B, H, T, Dh = x.shape
    hs = Dh // 4
    s4 = x.view(B, H, T, hs, 4)
    c = cos[:T].view(1, 1, T, hs).to(x.dtype)
    s = sin[:T].view(1, 1, T, hs).to(x.dtype)
    q0, q1, q2, q3 = s4.unbind(-1)
    return torch.stack([q0 * c - q3 * s, q1 * c + q2 * s, q2 * c - q1 * s, q3 * c + q0 * s], dim=-1).view(B, H, T, Dh)


def apply_standard_rope(x, cos, sin):
    T = x.size(2)
    c = cos[:T].view(1, 1, T, -1).to(x.dtype)
    s = sin[:T].view(1, 1, T, -1).to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int):
        super().__init__()
        self.w12 = QLinear(d_model, 2 * hidden_dim, bias=False)
        self.w3 = QLinear(hidden_dim, d_model, bias=False)

    def forward(self, x):
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


class SlowGlialBath(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.raw_decay = nn.Parameter(torch.linspace(-3.5, -0.5, d_model))
        self.proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.proj.weight, std=0.01)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, T, D = h.shape
        G = 8
        dg = D // G
        rates = F.softplus(self.raw_decay.view(G, dg).mean(dim=-1)) * 0.25  # (G,)
        if T <= 512:
            pos = torch.arange(T, device=h.device, dtype=torch.float32)
            dist = (pos[:, None] - pos[None, :]).clamp(min=0)
            causal = torch.tril(torch.ones(T, T, device=h.device, dtype=torch.float32))
            W = torch.exp(-rates.view(1, G, 1, 1) * dist.view(1, 1, T, T)) * causal.view(1, 1, T, T)
            W = W / (W.sum(dim=-1, keepdim=True) + 1e-6)
            hg = h.float().view(B, T, G, dg).transpose(1, 2)
            bath = torch.matmul(W, hg).transpose(1, 2).contiguous().view(B, T, D).to(h.dtype)
        else:
            # O(T) recurrence for arbitrary length extrapolation (T=1024, 2048+)
            alphas = torch.exp(-rates).view(1, G, 1)  # (1, G, 1)
            hg = h.float().view(B, T, G, dg)
            outs = []
            state = torch.zeros(B, G, dg, device=h.device, dtype=torch.float32)
            norm = torch.zeros(1, G, 1, device=h.device, dtype=torch.float32)
            for t in range(T):
                state = alphas * state + hg[:, t]
                norm = alphas * norm + 1.0
                outs.append(state / (norm + 1e-6))
            bath = torch.stack(outs, dim=1).view(B, T, D).to(h.dtype)
        return self.proj(bath)


class FastThreeTierMemory(nn.Module):
    def __init__(self, d_model: int, vocab_size: int, n_buckets: int = 65536, hash_dim: int = 128):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_buckets = n_buckets
        self.hash_table = nn.Embedding(n_buckets, hash_dim)
        nn.init.normal_(self.hash_table.weight, std=0.02)
        self.hash_to_d = nn.Linear(hash_dim, d_model, bias=False)
        nn.init.normal_(self.hash_to_d.weight, std=0.02)
        self.gate_hash = nn.Linear(d_model, 1, bias=True)
        nn.init.zeros_(self.gate_hash.weight); nn.init.constant_(self.gate_hash.bias, 0.0)
        self.gate_copy = nn.Linear(d_model, 1, bias=True)
        nn.init.zeros_(self.gate_copy.weight); nn.init.constant_(self.gate_copy.bias, -1.0)
        self.ngram_weights = nn.Parameter(torch.tensor([0.5, 2.0, 4.0]))
        self.raw_copy_decay = nn.Parameter(torch.tensor(-3.0))
        self.glial = SlowGlialBath(d_model)

    def _probs_j(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        if T <= 1:
            return torch.zeros((B, T, 0), device=idx.device, dtype=torch.float32)
        strict_causal = torch.tril(torch.ones(T, T, device=idx.device, dtype=torch.bool), diagonal=-1)
        eq1 = (idx.unsqueeze(2) == idx.unsqueeze(1)) & strict_causal.unsqueeze(0)
        eq2 = eq1 & F.pad(eq1[:, :-1, :-1], (1, 0, 1, 0), value=False)
        eq3 = eq2 & F.pad(eq2[:, :-1, :-1], (1, 0, 1, 0), value=False)
        w1, w2, w3 = F.softplus(self.ngram_weights)
        pos = torch.arange(T, device=idx.device, dtype=torch.float32)
        dist = (pos[:, None] - pos[None, :]).clamp(min=0)
        decay = torch.exp(-F.softplus(self.raw_copy_decay) * dist).unsqueeze(0)
        scores = (w1 * eq1.float() + w2 * eq2.float() + w3 * eq3.float()) * decay
        scores[:, :, -1] = 0.0
        return scores[:, :, :-1] / (scores.sum(dim=-1, keepdim=True) + 1.0)

    def enrich_and_add_copy(self, idx: torch.Tensor, h: torch.Tensor, lm_head, norm_f):
        B, T = idx.shape
        x0 = idx.long()
        x1 = F.pad(x0, (1, 0), value=0)[:, :T]
        x2 = F.pad(x0, (2, 0), value=0)[:, :T]
        mask = self.n_buckets - 1
        h2 = ((x0 * 2654435761) ^ (x1 * 2246822519)) & mask
        h3 = ((h2 * 3266489917) ^ (x2 * 668265263)) & mask
        mem_vec = self.hash_to_d(0.5 * (self.hash_table(h2) + self.hash_table(h3)))
        g = torch.sigmoid(self.gate_hash(h))
        h_en = h + g * mem_vec + self.glial(h)
        logits = lm_head(norm_f(h_en))
        g_copy = F.softplus(self.gate_copy(h))
        probs_j = self._probs_j(idx)
        return fast_episodic_copy_add(logits, idx, probs_j, g_copy)


# ==================== Model Blocks (Quantization-Ready & Triton-Fused) ====================
class TritonSU2Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, swiglu_hidden: int, dt: float = 0.5):
        super().__init__()
        self.d_model = d_model
        self.n_spinors = d_model // 4
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dt = dt

        self.qkv = QLinear(d_model, 3 * d_model, bias=False)
        self.proj = QLinear(d_model, d_model, bias=False)
        self.raw_decay = nn.Parameter(torch.linspace(-5.5, 0.0, n_heads))
        init_p = torch.tensor([0.5, 1.5, 2.5, 3.5, 5.0, 7.0][:n_heads])
        self.raw_power = nn.Parameter(torch.log(torch.expm1(init_p)))

        self.H_bias = nn.Parameter(torch.zeros(1, 1, self.n_spinors, 4))
        self.raw_gamma1 = nn.Parameter(torch.full((1, 1, self.n_spinors, 1), 0.55))
        s1 = torch.sign(torch.randn(1, 1, self.n_spinors, 1)); s1[s1 == 0] = 1.0
        self.omega1 = nn.Parameter(1.2 * s1)
        self.omega0_1 = nn.Parameter(0.5 * torch.randn(1, 1, self.n_spinors, 1))

        self.sf_w12 = QLinear(d_model, 2 * swiglu_hidden, bias=False)
        self.sf_w3 = QLinear(swiglu_hidden, d_model, bias=False)
        self.raw_gamma2 = nn.Parameter(torch.full((1, 1, self.n_spinors, 1), 0.55))
        s2 = torch.sign(torch.randn(1, 1, self.n_spinors, 1)); s2[s2 == 0] = 1.0
        self.omega2 = nn.Parameter(1.2 * s2)
        self.omega0_2 = nn.Parameter(0.5 * torch.randn(1, 1, self.n_spinors, 1))

    def forward(self, q_state, cos, sin, noise_std=0.0):
        B, T, S, _ = q_state.shape
        D = self.d_model
        q, k, v = self.qkv(q_state.view(B, T, D)).chunk(3, dim=-1)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_su2_spinor_rope(F.normalize(q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), dim=-1), cos, sin).to(v.dtype)
        k = apply_su2_spinor_rope(F.normalize(k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), dim=-1), cos, sin).to(v.dtype)

        rates = F.softplus(self.raw_decay)
        powers = 1.0 + F.softplus(self.raw_power)
        out = triton_su2_quartic_attn(q, k, v, rates, powers)

        H_eff = self.proj(out.transpose(1, 2).contiguous().view(B, T, D)).view(B, T, S, 4) + self.H_bias
        q_state = triton_su2_spinor_step(
            q_state, H_eff, self.omega1, self.omega0_1, F.softplus(self.raw_gamma1), self.dt, noise_std=noise_std
        )
        x1, x2 = self.sf_w12(q_state.view(B, T, D)).chunk(2, dim=-1)
        H_loc = self.sf_w3(F.silu(x1) * x2).view(B, T, S, 4)
        q_state = triton_su2_spinor_step(
            q_state, H_loc, self.omega2, self.omega0_2, F.softplus(self.raw_gamma2), self.dt, noise_std=noise_std
        )
        return q_state


class QuantLlamaBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, swiglu_hidden: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = QLinear(d_model, 3 * d_model, bias=False)
        self.proj = QLinear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, swiglu_hidden)

    def forward(self, x, cos, sin, noise_std=0.0):
        B, T, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = apply_standard_rope(q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        k = apply_standard_rope(k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), cos, sin)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(out.transpose(1, 2).contiguous().view(B, T, D))
        x = x + self.mlp(self.norm2(x))
        return x


class Round7LM(nn.Module):
    def __init__(self, vocab_size, max_ctx, d_model, n_heads, n_layers, arch="su2", use_3tier=True, weight_tied=False):
        super().__init__()
        self.arch = arch
        self.use_3tier = use_3tier
        self.weight_tied = weight_tied
        self.n_layers = n_layers
        self.d_model = d_model
        self.n_spinors = d_model // 4
        self.n_heads = n_heads

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        swiglu_h = int(round((8.0 / 3.0) * d_model / 16) * 16)

        n_unique = 1 if weight_tied else n_layers
        if arch == "su2":
            self.blocks = nn.ModuleList([TritonSU2Block(d_model, n_heads, swiglu_h) for _ in range(n_unique)])
            self.rope_pairs = (d_model // n_heads) // 4
        else:
            self.blocks = nn.ModuleList([QuantLlamaBlock(d_model, n_heads, swiglu_h) for _ in range(n_unique)])
            self.rope_pairs = (d_model // n_heads) // 2

        cos, sin = precompute_rope_2d(max_ctx, self.rope_pairs)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        if use_3tier:
            self.memory = FastThreeTierMemory(d_model, vocab_size, n_buckets=65536, hash_dim=128)
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def _get_rope(self, T, dev):
        if T > self.rope_cos.size(0):
            cos, sin = precompute_rope_2d(T, self.rope_pairs, device=dev)
            return cos, sin
        return self.rope_cos, self.rope_sin

    def forward(self, idx, targets=None, noise_std=0.0, n_steps=None, return_trajectory=False):
        B, T = idx.shape
        cos, sin = self._get_rope(T, idx.device)
        x = self.tok_emb(idx)
        K = n_steps if n_steps is not None else self.n_layers
        traj = []

        if self.arch == "su2":
            q = F.normalize(x.view(B, T, self.n_spinors, 4), dim=-1, eps=1e-6)
            for step_i in range(K):
                blk = self.blocks[0] if self.weight_tied else self.blocks[step_i]
                q_next = blk(q, cos, sin, noise_std=noise_std)
                if return_trajectory:
                    traj.append((q_next.detach().float() - q.detach().float()).pow(2).mean().sqrt().item())
                q = q_next
            h = q.view(B, T, self.d_model)
        else:
            for step_i in range(K):
                blk = self.blocks[0] if self.weight_tied else self.blocks[step_i]
                x_next = blk(x, cos, sin)
                if return_trajectory:
                    traj.append((x_next.detach().float() - x.detach().float()).pow(2).mean().sqrt().item())
                x = x_next
            h = x

        if self.use_3tier:
            logits = self.memory.enrich_and_add_copy(idx, h, self.lm_head, self.norm_f)
        else:
            logits = self.lm_head(self.norm_f(h))

        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        if return_trajectory:
            return logits, loss, traj
        return logits, loss


# ==================== Main Showdown Runner ====================
if __name__ == "__main__":
    enc = tiktoken.get_encoding("gpt2")
    BPE_VOCAB = enc.n_vocab
    print("Loading WikiText-103...")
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

    train_bpe = tokenize_split(ds["train"]["text"], max_tokens=15_000_000)
    val_bpe = tokenize_split(ds["validation"]["text"], max_tokens=None)
    print(f"Tokenized | train={len(train_bpe):,} | val={len(val_bpe):,}")

    BLOCK, BS, STEPS, D_MODEL, N_HEADS, N_LAYERS = 256, 32, 1500, 288, 6, 6

    def get_batch(split, block=BLOCK, bs=BS):
        src = train_bpe if split == "train" else val_bpe
        ix = torch.randint(len(src) - block - 1, (bs,))
        x = torch.stack([src[i : i + block] for i in ix]).long().to(device)
        y = torch.stack([src[i + 1 : i + block + 1] for i in ix]).long().to(device)
        return x, y

    @torch.no_grad()
    def eval_bpe(model, block=BLOCK, bs=BS, n_batches=30, tail_only=False):
        model.eval()
        losses = []
        # Deterministic strided eval across val_bpe for low-variance fair comparison
        stride = max((len(val_bpe) - block - 2) // (n_batches * bs), 1)
        pos_idx = 0
        for _ in range(n_batches):
            xs, ys = [], []
            for _ in range(bs):
                s = (pos_idx * stride) % (len(val_bpe) - block - 1)
                pos_idx += 1
                xs.append(val_bpe[s : s + block])
                ys.append(val_bpe[s + 1 : s + block + 1])
            x = torch.stack(xs).long().to(device)
            y = torch.stack(ys).long().to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits, _ = model(x)
                if tail_only:
                    half = block // 2
                    loss = F.cross_entropy(logits[:, half:].reshape(-1, logits.size(-1)), y[:, half:].reshape(-1))
                else:
                    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            losses.append(loss.item())
        model.train()
        return float(np.mean(losses))

    def train_bpe_model(model, name, steps=STEPS, lr=6e-4):
        model = model.to(device)
        hash_p = [p for n, p in model.named_parameters() if "hash_table" in n]
        core_p = [p for n, p in model.named_parameters() if "hash_table" not in n]
        groups = [{"params": core_p, "lr": lr, "weight_decay": 0.1}]
        if hash_p:
            groups.append({"params": hash_p, "lr": lr * 3.0, "weight_decay": 0.0})
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.95))
        warmup = min(100, steps // 5)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda s: (s + 1) / warmup if s < warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(steps - warmup, 1)))
        )
        scaler = torch.amp.GradScaler("cuda")
        t0 = time.time()
        print(f"\n=== Training {name} ({steps} steps) ===")
        for step in range(steps + 1):
            if step % 500 == 0 or step == steps:
                vl = eval_bpe(model, n_batches=20)
                el = time.time() - t0
                print(f"  step {step:4d}/{steps} | val loss {vl:.3f} (ppl {math.exp(min(vl,20)):6.1f}) | {el:5.1f}s ({(step*BS*BLOCK)/max(el,1e-3)/1e3:5.1f}k tok/s)")
                if step == steps:
                    break
            x, y = get_batch("train")
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                _, loss = model(x, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
        return model, time.time() - t0

    # Train 6B (Triton SU(2) + Fast 3-Tier) and 6C (Llama + Fast 3-Tier)
    torch.manual_seed(42)
    m_su2 = Round7LM(BPE_VOCAB, 2048, D_MODEL, N_HEADS, N_LAYERS, arch="su2", use_3tier=True)
    m_su2, wall_su2 = train_bpe_model(m_su2, "6B. Triton SU(2) + Fast 3-Tier")

    torch.manual_seed(42)
    m_llama = Round7LM(BPE_VOCAB, 2048, D_MODEL, N_HEADS, N_LAYERS, arch="llama", use_3tier=True)
    m_llama, wall_llama = train_bpe_model(m_llama, "6C. Modern Llama + Fast 3-Tier")

    # =========================================================================
    # EXP 7A: Extreme Weight + Activation Quantization (Post-hoc + W2A4 QAT)
    # =========================================================================
    print("\n================ EXP 7A: Weight + Activation Quantization Showdown ================")
    quant_ladder = [
        ("FP16", 16, 16),
        ("W8A8", 8, 8),
        ("W4A8", 4, 8),
        ("W4A4", 4, 4),
        ("W2A4", 2, 4),
    ]
    res_7a = {"su2_posthoc": {}, "llama_posthoc": {}, "su2_qat_w2a4": None, "llama_qat_w2a4": None}
    for label, wb, ab in quant_ladder:
        set_quant_mode(m_su2, wb, ab)
        set_quant_mode(m_llama, wb, ab)
        l_s = eval_bpe(m_su2, n_batches=30)
        l_l = eval_bpe(m_llama, n_batches=30)
        res_7a["su2_posthoc"][label] = round(math.exp(min(l_s, 20.0)), 2)
        res_7a["llama_posthoc"][label] = round(math.exp(min(l_l, 20.0)), 2)
        print(f"  [Post-Hoc {label:4s}] SU(2)+3T: {l_s:.3f} (ppl {res_7a['su2_posthoc'][label]:8.1f}) | Llama+3T: {l_l:.3f} (ppl {res_7a['llama_posthoc'][label]:8.1f})")

    # Restore FP16 before cloning for W2A4 QAT (so Exp 7B uses clean FP16 checkpoints!)
    set_quant_mode(m_su2, 16, 16)
    set_quant_mode(m_llama, 16, 16)

    # =========================================================================
    # EXP 7B: Zero-Shot Context Length Extrapolation (256 -> 512 -> 1024 -> 2048)
    # =========================================================================
    print("\n================ EXP 7B: Zero-Shot Length Extrapolation (ctx=256 -> 2048) ================")
    res_7b = {"su2_full": {}, "llama_full": {}, "su2_tail": {}, "llama_tail": {}}
    for T_eval, bs_eval, nb_eval in [(256, 16, 20), (512, 8, 20), (1024, 4, 20), (2048, 2, 20)]:
        ls_f = eval_bpe(m_su2, block=T_eval, bs=bs_eval, n_batches=nb_eval, tail_only=False)
        ll_f = eval_bpe(m_llama, block=T_eval, bs=bs_eval, n_batches=nb_eval, tail_only=False)
        ls_t = eval_bpe(m_su2, block=T_eval, bs=bs_eval, n_batches=nb_eval, tail_only=True)
        ll_t = eval_bpe(m_llama, block=T_eval, bs=bs_eval, n_batches=nb_eval, tail_only=True)
        res_7b["su2_full"][str(T_eval)] = round(math.exp(min(ls_f, 20.0)), 2)
        res_7b["llama_full"][str(T_eval)] = round(math.exp(min(ll_f, 20.0)), 2)
        res_7b["su2_tail"][str(T_eval)] = round(math.exp(min(ls_t, 20.0)), 2)
        res_7b["llama_tail"][str(T_eval)] = round(math.exp(min(ll_t, 20.0)), 2)
        print(
            f"  T={T_eval:4d} | Full PPL — SU(2)+3T: {res_7b['su2_full'][str(T_eval)]:7.1f} vs Llama+3T: {res_7b['llama_full'][str(T_eval)]:7.1f} "
            f"| Tail-Half PPL — SU(2)+3T: {res_7b['su2_tail'][str(T_eval)]:7.1f} vs Llama+3T: {res_7b['llama_tail'][str(T_eval)]:7.1f}"
        )

    # Now run 250-step W2A4 QAT on both models (in-place after Exp 7B is complete)
    print("\n--- Exp 7A Part 2: 250-Step W2A4 QAT Fine-Tuning ---")
    set_quant_mode(m_su2, 2, 4)
    set_quant_mode(m_llama, 2, 4)
    m_su2, _ = train_bpe_model(m_su2, "6B SU(2)+3T [W2A4 QAT]", steps=250, lr=2e-4)
    m_llama, _ = train_bpe_model(m_llama, "6C Llama+3T [W2A4 QAT]", steps=250, lr=2e-4)
    l_sq = eval_bpe(m_su2, n_batches=35)
    l_lq = eval_bpe(m_llama, n_batches=35)
    res_7a["su2_qat_w2a4"] = round(math.exp(min(l_sq, 20.0)), 2)
    res_7a["llama_qat_w2a4"] = round(math.exp(min(l_lq, 20.0)), 2)
    print(f"  [W2A4 QAT Final] SU(2)+3T: {l_sq:.3f} (ppl {res_7a['su2_qat_w2a4']:6.1f}) | Llama+3T: {l_lq:.3f} (ppl {res_7a['llama_qat_w2a4']:6.1f})")

    del m_su2, m_llama
    torch.cuda.empty_cache()

    # =========================================================================
    # EXP 7C: Weight-Tied Looped Contracting Attractor (Depth Extrapolation K=6 -> 48)
    # Multi-Hop Pointer Chasing: graph of 16 edges (node_a -> node_b), query [start_node, HOP_k] -> target_node
    # Trained at K=6 on 1..4 hops; tested at K=2..48 on 4-hop (ID) and 6-hop (OOD)!
    # =========================================================================
    print("\n================ EXP 7C: Looped Contracting Attractor (Depth K=6 -> 48) ================")
    V_HOP = 40  # nodes 0..23, sep=24, query=25, hop tokens 26..33 (1..8 hops)
    N_NODES = 24
    SEP_TOK, Q_TOK, HOP_BASE = 24, 25, 25  # HOP_k = 25 + k

    def make_hop_batch(bs=64, max_hops=4, fixed_hops=None):
        # Sequence: [u0, v0, u1, v1, ..., u15, v15, SEP, start, HOP_k] -> predict target after k hops
        # Length = 32 + 3 = 35 tokens; loss evaluated on final position!
        n_edges = 16
        xs = torch.zeros((bs, 2 * n_edges + 3), dtype=torch.long)
        ys = torch.zeros((bs,), dtype=torch.long)
        for b in range(bs):
            perm = np.random.permutation(N_NODES)
            # Random permutation cycle / chain of length 16 (every node has unique out-edge)
            chain = perm[:n_edges + 1]
            edge_pairs = [(int(chain[i]), int(chain[i + 1])) for i in range(n_edges)]
            # Shuffle edge presentation order in prompt!
            order = np.random.permutation(n_edges)
            for idx_e, e_i in enumerate(order):
                xs[b, 2 * idx_e] = edge_pairs[e_i][0]
                xs[b, 2 * idx_e + 1] = edge_pairs[e_i][1]
            h_k = fixed_hops if fixed_hops is not None else np.random.randint(1, max_hops + 1)
            start_pos = np.random.randint(0, n_edges - h_k + 1)
            xs[b, 2 * n_edges] = SEP_TOK
            xs[b, 2 * n_edges + 1] = int(chain[start_pos])
            xs[b, 2 * n_edges + 2] = HOP_BASE + h_k
            ys[b] = int(chain[start_pos + h_k])
        return xs.to(device), ys.to(device)

    def train_looped(arch_name, arch, steps=800):
        torch.manual_seed(42)
        m = Round7LM(V_HOP, 64, d_model=144, n_heads=6, n_layers=6, arch=arch, use_3tier=False, weight_tied=True).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        for step in range(steps):
            x, y = make_hop_batch(bs=64, max_hops=4)
            opt.zero_grad(set_to_none=True)
            # Train with K=6 shared loops (with small random K in {5,6,7} on last 20% or fixed K=6? Keep clean fixed K=6!)
            logits, _ = m(x, n_steps=6)
            loss = F.cross_entropy(logits[:, -1], y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
        m.eval()
        # Evaluate across unrolled depths K = 2..48 on 4-hop ID and 6-hop OOD
        depths = [2, 4, 6, 8, 12, 16, 24, 32, 48]
        out_c = {"depths": depths, "acc_4hop": [], "loss_4hop": [], "acc_6hop": [], "step_delta_k48": []}
        with torch.no_grad():
            x4, y4 = make_hop_batch(bs=256, fixed_hops=4)
            x6, y6 = make_hop_batch(bs=256, fixed_hops=6)
            for K in depths:
                l4, _, traj = m(x4, n_steps=K, return_trajectory=True)
                l6, _ = m(x6, n_steps=K)
                acc4 = (l4[:, -1].argmax(-1) == y4).float().mean().item() * 100.0
                loss4 = F.cross_entropy(l4[:, -1], y4).item()
                acc6 = (l6[:, -1].argmax(-1) == y6).float().mean().item() * 100.0
                out_c["acc_4hop"].append(round(acc4, 1))
                out_c["loss_4hop"].append(round(loss4, 3))
                out_c["acc_6hop"].append(round(acc6, 1))
                if K == 48:
                    out_c["step_delta_k48"] = [round(v, 5) for v in traj]
            # Estimate asymptotic Lyapunov contraction rate from steps 12..48
            deltas = np.array(out_c["step_delta_k48"][12:]) + 1e-8
            lyap = float(np.polyfit(np.arange(len(deltas)), np.log(deltas), 1)[0])
            out_c["lyapunov_rate"] = round(lyap, 4)
        print(f"  [{arch_name}] 4-hop acc K=6->48: {dict(zip(depths, out_c['acc_4hop']))}")
        print(f"  [{arch_name}] 4-hop loss K=6->48: {dict(zip(depths, out_c['loss_4hop']))}")
        print(f"  [{arch_name}] 6-hop OOD  K=6->48: {dict(zip(depths, out_c['acc_6hop']))} | lyap={out_c['lyapunov_rate']}")
        return out_c

    res_7c = {
        "su2_tied": train_looped("Weight-Tied Complex SU(2)", "su2", steps=800),
        "llama_tied": train_looped("Weight-Tied Modern Llama", "llama", steps=800),
    }

    # ==================== Save & Plot All Three Round 7 Showdowns ====================
    all_res = {
        "train_wall_s": {"su2_3tier": round(wall_su2, 1), "llama_3tier": round(wall_llama, 1)},
        "exp7a_quant": res_7a,
        "exp7b_length": res_7b,
        "exp7c_depth": res_7c,
    }
    Path("r7_results.json").write_text(json.dumps(all_res, indent=2))

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.2))

    # Panel 1: Exp 7A Quantization Ladder + W2A4 QAT
    q_labels = ["FP16", "W8A8", "W4A8", "W4A4", "W2A4\n(Post)", "W2A4\n(QAT)"]
    su2_q = [res_7a["su2_posthoc"][k] for k in ["FP16", "W8A8", "W4A8", "W4A4", "W2A4"]] + [res_7a["su2_qat_w2a4"]]
    lla_q = [res_7a["llama_posthoc"][k] for k in ["FP16", "W8A8", "W4A8", "W4A4", "W2A4"]] + [res_7a["llama_qat_w2a4"]]
    x_pos = np.arange(len(q_labels))
    w = 0.36
    b1 = axes[0].bar(x_pos - w / 2, su2_q, w, color="#d62728", label="6B SU(2)+3-Tier (S_act=2.0)")
    b2 = axes[0].bar(x_pos + w / 2, lla_q, w, color="#1f77b4", label="6C Llama+3-Tier (S_act=8.4)")
    axes[0].set_yscale("log")
    axes[0].set_xticks(x_pos); axes[0].set_xticklabels(q_labels, fontsize=8.5)
    axes[0].set_ylabel("WikiText-103 Perplexity (log scale, lower=better)")
    axes[0].set_title("Exp 7A: Weight + Activation Quantization")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)
    for bar, v in list(zip(b1, su2_q)) + list(zip(b2, lla_q)):
        txt = f"{v:.0f}" if v < 10000 else f"{v/1000:.0f}k"
        axes[0].text(bar.get_x() + bar.get_width() / 2, v * 1.08, txt, ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    # Panel 2: Exp 7B Zero-Shot Length Extrapolation (Tail-Half PPL)
    Ts = ["256", "512", "1024", "2048"]
    Ti = [256, 512, 1024, 2048]
    axes[1].plot(Ti, [res_7b["su2_tail"][t] for t in Ts], marker="o", linewidth=2.5, color="#d62728", label="6B SU(2)+3-Tier (Tail-Half PPL)")
    axes[1].plot(Ti, [res_7b["llama_tail"][t] for t in Ts], marker="^", linewidth=2.5, color="#1f77b4", label="6C Llama+3-Tier (Tail-Half PPL)")
    axes[1].plot(Ti, [res_7b["su2_full"][t] for t in Ts], marker="o", linestyle="--", alpha=0.6, color="#d62728", label="6B SU(2)+3-Tier (Full PPL)")
    axes[1].plot(Ti, [res_7b["llama_full"][t] for t in Ts], marker="^", linestyle="--", alpha=0.6, color="#1f77b4", label="6C Llama+3-Tier (Full PPL)")
    axes[1].axvline(256, color="gray", linestyle=":", label="Train ctx=256")
    axes[1].set_yscale("log")
    axes[1].set_xticks(Ti)
    axes[1].set_xlabel("Evaluation Context Length T (Zero-Shot)")
    axes[1].set_ylabel("Validation Perplexity (log scale)")
    axes[1].set_title("Exp 7B: Zero-Shot Length Extrapolation (1x -> 8x)")
    axes[1].legend(fontsize=7.5)
    axes[1].grid(alpha=0.3)

    # Panel 3: Exp 7C Looped Depth Extrapolation (K=2..48)
    Ds = res_7c["su2_tied"]["depths"]
    axes[2].plot(Ds, res_7c["su2_tied"]["loss_4hop"], marker="o", linewidth=2.5, color="#d62728", label=f"Weight-Tied SU(2) (lyap={res_7c['su2_tied']['lyapunov_rate']:.3f})")
    axes[2].plot(Ds, res_7c["llama_tied"]["loss_4hop"], marker="^", linewidth=2.5, color="#1f77b4", label=f"Weight-Tied Llama (lyap={res_7c['llama_tied']['lyapunov_rate']:.3f})")
    axes[2].axvline(6, color="gray", linestyle=":", label="Train depth K=6")
    axes[2].set_xlabel("Test-Time Unrolled Depth K")
    axes[2].set_ylabel("4-Hop Pointer-Chasing Loss (lower=better)")
    axes[2].set_title("Exp 7C: Looped Depth Extrapolation (K=6 -> 48)")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("r7_showdowns.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("ROUND7_ALL_DONE")
