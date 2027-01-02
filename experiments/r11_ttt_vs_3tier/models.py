"""Matched learned-decay transformers. No persistent state across examples."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from experiments import r8_controlled_ablation as r8
from llg_spinor.triton_su2 import fast_episodic_copy_add

DECAY, TIER, LINEAR, MLP = MODES = (
    "llama_decay",
    "llama_3tier",
    "llama_ttt_linear",
    "llama_ttt_mlp",
)
C = 16
EPS = 1e-5


def predict(x, weights):
    if len(weights) == 1:
        return x @ weights[0]
    return x + F.gelu(x @ weights[0]) @ weights[1]


def step(weights, k, v, eta, keep):
    """One simultaneous descent step per head, on row-vector inputs.

    Objective = mean_i eta_i ||LN(predict(k_i)) - v_i||^2.
    Decoupled forgetting multiplies the pre-update weights by prod_i keep_i.
    All expressions remain differentiable for the outer optimizer.
    """
    if len(weights) == 2:
        a = k @ weights[0]
        h = F.gelu(a)
        y = k + h @ weights[1]
    else:
        y = k @ weights[0]
    centered = y - y.mean(-1, keepdim=True)
    inv = torch.rsqrt(centered.square().mean(-1, keepdim=True) + EPS)
    z = centered * inv
    g = (2 / k.size(-2)) * eta * (z - v)
    dy = inv * (g - g.mean(-1, keepdim=True) - z * (g * z).mean(-1, keepdim=True))
    if len(weights) == 2:
        deriv = 0.5 * (1 + torch.erf(a / math.sqrt(2))) + a * torch.exp(
            -0.5 * a.square()
        ) / math.sqrt(2 * math.pi)
        grads = (k.mT @ ((dy @ weights[1].mT) * deriv), h.mT @ dy)
    else:
        grads = (k.mT @ dy,)
    decay = keep.prod(-2, keepdim=True)
    return tuple(decay * w - g for w, g in zip(weights, grads))


class FastWeights(nn.Module):
    def __init__(self, d, mlp):
        super().__init__()
        self.heads, self.width, hidden = (6, 48, 72) if d == 384 else (3, 32, 64)
        h, m = self.heads, self.width
        self.norm = nn.LayerNorm(d, elementwise_affine=d == 192)
        self.qkv = nn.Linear(d, 3 * h * m, bias=False)
        self.rates = nn.Linear(d, 2 * h, bias=False)
        self.out = nn.Linear(h * m, d, bias=False)
        nn.init.normal_(self.out.weight, std=0.005)
        dims = [(m, hidden), (hidden, m)] if mlp else [(m, m)]
        self.initial = nn.ParameterList(
            [nn.Parameter(torch.randn(h, i, j) / math.sqrt(i)) for i, j in dims]
        )

    def forward(self, x):
        b, t, _d = x.shape
        h, m = self.heads, self.width
        z = self.norm(x)
        q, k, v = self.qkv(z).view(b, t, 3, h, m).permute(2, 0, 3, 1, 4).float()
        lr, forget = self.rates(z).view(b, t, 2, h, 1).permute(2, 0, 3, 1, 4).float()
        eta = 0.04 * lr.sigmoid()
        keep = 1 - 0.005 * forget.sigmoid()
        with torch.autocast(x.device.type, enabled=False):
            weights = tuple(w.expand(b, -1, -1, -1) for w in self.initial)
            outputs = []
            for i in range(0, t, C):
                s = slice(i, i + C)
                # Every read precedes ALL writes in this chunk.
                outputs.append(predict(q[:, :, s], weights))
                if i + C < t:
                    weights = step(
                        weights, k[:, :, s], v[:, :, s], eta[:, :, s], keep[:, :, s]
                    )
            y = F.layer_norm(torch.cat(outputs, 2), (m,), eps=EPS)
        return x + self.out(y.transpose(1, 2).reshape(b, t, h * m))


class ThreeTier(r8.FastThreeTierMemory):
    """R6/R8 memory with a smaller trainable table and eight explicit EMA rates."""

    def __init__(self, d, vocab):
        super().__init__(d, vocab, 63389 if d == 384 else 3869, 26)
        self.glial.raw_decay = nn.Parameter(
            self.glial.raw_decay.detach().view(8, -1).mean(-1)
        )

    def bath(self, x):
        b, t, _d = x.shape
        pos = torch.arange(t, device=x.device, dtype=torch.float32)
        lag = pos[:, None] - pos[None, :]
        rate = F.softplus(self.glial.raw_decay)[:, None, None] * 0.25
        w = torch.exp(-rate * lag.clamp_min(0)).tril()
        w = w / (w.sum(-1, keepdim=True) + 1e-6)
        y = w @ x.view(b, t, 8, -1).transpose(1, 2)
        return self.glial.proj(y.transpose(1, 2).reshape_as(x).to(x.dtype))

    def enrich_and_add_copy(self, idx, h, lm_head, norm_f):
        x1 = F.pad(idx, (1, 0))[:, :-1]
        x2 = F.pad(idx, (2, 0))[:, :-2]
        h2 = ((idx * 2654435761) ^ (x1 * 2246822519)) % self.n_buckets
        h3 = ((h2 * 3266489917) ^ (x2 * 668265263)) % self.n_buckets
        mem = self.hash_to_d(0.5 * (self.hash_table(h2) + self.hash_table(h3)))
        logits = lm_head(norm_f(h + self.gate_hash(h).sigmoid() * mem + self.bath(h)))
        gain = F.softplus(self.gate_copy(h))
        probs = self._probs_j(idx)
        if self.vocab_size <= 256:
            # Exact R6 scatter, inexpensive for the synthetic vocabulary.
            mass = torch.zeros_like(logits, dtype=torch.float32)
            mass.scatter_add_(2, idx[:, None, 1:].expand_as(probs), probs)
            return logits + gain * torch.log1p(20 * mass)
        return fast_episodic_copy_add(logits, idx, probs, gain)


class Model(nn.Module):
    def __init__(self, mode, small=False):
        super().__init__()
        assert mode in MODES
        d, layers, vocab, ff = (192, 4, 128, 512) if small else (384, 6, 50257, 888)
        self.tok_emb = nn.Embedding(vocab, d)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        self.norm_f = r8.RMSNorm(d)
        self.memory = None
        if mode == TIER:
            self.memory = ThreeTier(d, vocab)
        if mode in (MLP, LINEAR):
            self.memory = FastWeights(d, mode == MLP)
        # Each group of eight SwiGLU neurons costs 24*d trainable weights.
        cost = sum(p.numel() for p in self.memory.parameters()) if self.memory else 0
        assert cost % (24 * d) == 0
        groups, extra = divmod(ff * layers // 8 - cost // (24 * d), layers)
        self.widths = [8 * (groups + (i < extra)) for i in range(layers)]
        self.blocks = nn.ModuleList(
            r8.LlamaBlock(d, 6, f, use_decay=True) for f in self.widths
        )
        cos, sin = r8.precompute_rope_2d(2048, d // 12)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, idx):
        x = self.tok_emb(idx)
        for block in self.blocks:
            x = block(x, self.cos, self.sin)
        if isinstance(self.memory, ThreeTier):
            return self.memory.enrich_and_add_copy(idx, x, self.lm_head, self.norm_f)
        if self.memory is not None:
            x = self.memory(x)
        return self.lm_head(self.norm_f(x))
