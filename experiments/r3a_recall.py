"""Round 3A: Long-Range Multi-Query Associative Recall ('Needle in a Haystack').
Tests whether softmax-free LLG spin models can actually retrieve distant key-value needles,
or whether local exponential decay breaks down once true long-range routing is required.
"""
import math
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from r2_common import (
    MLP, QuantLinear, count_params, get_device, llg_step,
)

torch.manual_seed(42)
np.random.seed(42)
device = get_device()


# --- Multi-Query Associative Recall Dataset (Zoology-style) ---
# Vocab: 0..31 = KEYS, 32..63 = VALUES, 64 = SEP/QUERY marker
N_KEYS = 24
N_VALS = 24
SEP_TOK = 48
AR_VOCAB = 49
N_PAIRS = 16
N_QUERIES = 8
# Sequence: [k0, v0, ..., k15, v15, SEP, qk0, qv0, ..., qk7, qv7]
SEQ_LEN = 2 * N_PAIRS + 1 + 2 * N_QUERIES  # 32 + 1 + 16 = 49 tokens (input len = 48)


def sample_ar_batch(batch_size: int, device: torch.device):
    # Unique keys AND unique values per sequence (bag-of-values ceiling = 1/16 = 6.25%!)
    keys = torch.stack([torch.randperm(N_KEYS)[:N_PAIRS] for _ in range(batch_size)])
    vals = torch.stack([torch.randperm(N_VALS)[:N_PAIRS] + N_KEYS for _ in range(batch_size)])

    # Interleave pairs: (B, 2*N_PAIRS)
    pairs = torch.stack([keys, vals], dim=-1).view(batch_size, 2 * N_PAIRS)

    # Pick N_QUERIES distinct indices from 0..N_PAIRS-1 to query (covers Near, Mid, Far distances!)
    q_idx = torch.stack([torch.randperm(N_PAIRS)[:N_QUERIES] for _ in range(batch_size)])
    q_keys = torch.gather(keys, 1, q_idx)
    q_vals = torch.gather(vals, 1, q_idx)
    queries = torch.stack([q_keys, q_vals], dim=-1).view(batch_size, 2 * N_QUERIES)

    sep = torch.full((batch_size, 1), SEP_TOK, dtype=torch.long)
    seq = torch.cat([pairs, sep, queries], dim=1)  # (B, 65)

    x = seq[:, :-1].to(device)
    y = seq[:, 1:].to(device)

    # Loss mask: True ONLY at positions where x[t] == qk_r and y[t] == qv_r
    # In seq: SEP is at index 48; qk_r is at 49 + 2*r; qv_r is at 50 + 2*r
    # So in x/y: target y[49 + 2*r] == qv_r
    mask = torch.zeros_like(y, dtype=torch.bool)
    q_positions = [2 * N_PAIRS + 1 + 2 * r for r in range(N_QUERIES)]
    for p in q_positions:
        mask[:, p] = True

    # Distance from query position back to original value token position (2*q_idx + 1)
    q_pos_t = torch.tensor(q_positions, dtype=torch.long).unsqueeze(0)  # (1, Q)
    distances = (q_pos_t - (2 * q_idx + 1)).to(device)  # (B, Q)
    return x, y, mask, distances, q_positions


# --- Unified Spintronic & Baseline Building Blocks ---
class UnifiedFieldCoupling(nn.Module):
    """Supports:
    - 'softmax': standard causal softmax(QK^T)
    - 'local_exchange': pure causal exponential decay (no QK routing)
    - 'poly_decay': NO softmax! ((1 + q_hat . k_hat)/2)^power * optional_decay
      power=1 is bilinear spin-spin; power=4 is quartic (4-spin) sharpening!
    """
    def __init__(self, d_model, n_heads, coupling="softmax", power=1, use_decay=True, bits=32):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.coupling = coupling
        self.power = power
        self.use_decay = use_decay

        if coupling == "local_exchange":
            self.v_proj = QuantLinear(d_model, d_model, bias=False, bits=bits)
        else:
            self.qkv = QuantLinear(d_model, 3 * d_model, bias=False, bits=bits)
        self.proj = QuantLinear(d_model, d_model, bias=False, bits=bits)

        if coupling in ("local_exchange", "poly_decay") and use_decay:
            # Wide range of decay lengths, including very long-range heads (~0.01 decay)
            init_rates = torch.linspace(-4.5, 0.2, n_heads)
            self.raw_decay = nn.Parameter(init_rates)

    def forward(self, x):
        B, T, D = x.shape
        if self.coupling == "softmax":
            q, k, v = self.qkv(x).chunk(3, dim=-1)
            q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            return self.proj(out.transpose(1, 2).contiguous().view(B, T, D))

        pos = torch.arange(T, device=x.device, dtype=torch.float32)
        dist = (pos[:, None] - pos[None, :]).clamp(min=0)
        causal = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.float32))

        if self.use_decay:
            rates = F.softplus(self.raw_decay).view(1, self.n_heads, 1, 1)
            window = torch.exp(-rates * dist.view(1, 1, T, T)) * causal.view(1, 1, T, T)
        else:
            window = causal.view(1, 1, T, T).expand(1, self.n_heads, T, T)

        if self.coupling == "local_exchange":
            w = window / (window.sum(dim=-1, keepdim=True) + 1e-6)
            v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            out = torch.matmul(w.to(v.dtype), v)
            return self.proj(out.transpose(1, 2).contiguous().view(B, T, D))

        # poly_decay: NO softmax! Pure polynomial spin dot-product sharpening
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = F.normalize(q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), dim=-1)
        k = F.normalize(k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2), dim=-1)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        sim = 0.5 * (1.0 + torch.matmul(q, k.transpose(-2, -1)))  # in [0, 1]
        scores = (sim ** self.power) * window.to(q.dtype)
        w = scores / (scores.sum(dim=-1, keepdim=True) + 1e-6)
        out = torch.matmul(w, v)
        return self.proj(out.transpose(1, 2).contiguous().view(B, T, D))


class UnifiedBlock(nn.Module):
    def __init__(
        self, d_model, n_heads,
        arch="spintronic",   # "standard" | "spintronic"
        coupling="softmax", power=1, use_decay=True,
        intra_mode="spin_field",  # "mlp" | "spin_field" | "none"
        strong_precession=True, bits=32, dt=0.5,
    ):
        super().__init__()
        self.arch = arch
        self.intra_mode = intra_mode
        self.dt = dt
        self.n_spins = d_model // 3

        if arch == "standard":
            self.ln1 = nn.LayerNorm(d_model)
            self.field = UnifiedFieldCoupling(d_model, n_heads, coupling="softmax", bits=32)
            self.ln2 = nn.LayerNorm(d_model)
            self.mlp = MLP(d_model)
        else:
            self.field = UnifiedFieldCoupling(d_model, n_heads, coupling=coupling, power=power, use_decay=use_decay, bits=bits)
            self.H_bias = nn.Parameter(torch.zeros(1, 1, self.n_spins, 3))
            self.raw_lam = nn.Parameter(torch.full((1, 1, self.n_spins, 1), 0.55))
            if strong_precession:
                signs = torch.sign(torch.randn(1, 1, self.n_spins, 1))
                signs[signs == 0] = 1.0
                self.gamma = nn.Parameter(1.2 * signs)
            else:
                self.gamma = nn.Parameter(0.3 * torch.randn(1, 1, self.n_spins, 1))

            if intra_mode == "mlp":
                self.ln2 = nn.LayerNorm(d_model)
                self.mlp = MLP(d_model)
            elif intra_mode == "spin_field":
                h = 4 * d_model
                self.sf_in = QuantLinear(d_model, h, bias=True, bits=bits)
                self.sf_out = QuantLinear(h, d_model, bias=False, bits=bits)
                self.raw_lam2 = nn.Parameter(torch.full((1, 1, self.n_spins, 1), 0.55))
                signs2 = torch.sign(torch.randn(1, 1, self.n_spins, 1))
                signs2[signs2 == 0] = 1.0
                self.gamma2 = nn.Parameter(1.2 * signs2 if strong_precession else 0.3 * torch.randn(1, 1, self.n_spins, 1))

    def forward(self, x, noise_std=0.0):
        if self.arch == "standard":
            x = x + self.field(self.ln1(x))
            x = x + self.mlp(self.ln2(x))
            return x

        B, T, D = x.shape
        m = F.normalize(x.view(B, T, self.n_spins, 3), dim=-1, eps=1e-6)
        H_eff = self.field(m.view(B, T, D)).view(B, T, self.n_spins, 3) + self.H_bias
        m = llg_step(m, H_eff, gamma=self.gamma, lam=F.softplus(self.raw_lam), dt=self.dt, noise_std=noise_std)

        if self.intra_mode == "spin_field":
            H_loc = self.sf_out(torch.tanh(self.sf_in(m.view(B, T, D)))).view(B, T, self.n_spins, 3)
            m = llg_step(m, H_loc, gamma=self.gamma2, lam=F.softplus(self.raw_lam2), dt=self.dt, noise_std=noise_std)
            return m.view(B, T, D)
        elif self.intra_mode == "mlp":
            out = m.view(B, T, D)
            return out + self.mlp(self.ln2(out))
        return m.view(B, T, D)


class UnifiedLM(nn.Module):
    def __init__(self, vocab_size, block_size=128, d_model=192, n_heads=4, n_layers=4, **block_kwargs):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.blocks = nn.ModuleList([UnifiedBlock(d_model, n_heads, **block_kwargs) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx, targets=None, mask=None, noise_std=0.0):
        B, T = idx.shape
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
        for blk in self.blocks:
            x = blk(x, noise_std=noise_std)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            if mask is not None:
                loss = F.cross_entropy(logits[mask], targets[mask])
            else:
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


@torch.no_grad()
def eval_ar(model, n_batches=30, batch_size=128, noise_std=0.0):
    model.eval()
    correct_all, total_all = 0, 0
    buckets = {"Near (1-16)": [0, 0], "Mid (17-32)": [0, 0], "Far (33-48)": [0, 0]}
    for _ in range(n_batches):
        x, y, mask, dists, q_positions = sample_ar_batch(batch_size, device)
        logits, _ = model(x, noise_std=noise_std)
        preds = logits[:, q_positions, :].argmax(dim=-1)  # (B, Q)
        gold = y[:, q_positions]  # (B, Q)
        hit = (preds == gold)
        correct_all += hit.sum().item()
        total_all += hit.numel()
        for name, (lo, hi) in [("Near (1-16)", (1, 16)), ("Mid (17-32)", (17, 32)), ("Far (33-48)", (33, 48))]:
            bm = (dists >= lo) & (dists <= hi)
            buckets[name][0] += hit[bm].sum().item()
            buckets[name][1] += bm.sum().item()
    model.train()
    return {
        "overall": 100.0 * correct_all / total_all,
        **{k: 100.0 * v[0] / max(v[1], 1) for k, v in buckets.items()},
    }


def train_ar(model, name, steps=1200, batch_size=256, lr=2e-3, train_noise=0.0):
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warmup = 60
    def lr_lambda(s):
        if s < warmup:
            return (s + 1) / warmup
        prog = (s - warmup) / max(steps - warmup, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    hist = {"step": [], "acc": []}
    t0 = time.time()
    print(f"=== AR Training {name} ({count_params(model)/1e6:.2f}M params) ===")
    for step in range(steps + 1):
        if step % 200 == 0 or step == steps:
            res = eval_ar(model, n_batches=15, noise_std=train_noise)
            hist["step"].append(step)
            hist["acc"].append(res["overall"])
            print(
                f"  step {step:4d}/{steps} | overall {res['overall']:5.1f}% | "
                f"Near {res['Near (1-16)']:5.1f}% | Mid {res['Mid (17-32)']:5.1f}% | Far {res['Far (33-48)']:5.1f}% | {time.time()-t0:.1f}s"
            )
            if step == steps:
                break
        x, y, mask, _, _ = sample_ar_batch(batch_size, device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda" if use_amp else "cpu", dtype=amp_dtype, enabled=use_amp):
            _, loss = model(x, y, mask=mask, noise_std=train_noise)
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
    final_clean = eval_ar(model, n_batches=30, noise_std=0.0)
    final_noisy = eval_ar(model, n_batches=30, noise_std=0.20)
    return model, hist, final_clean, final_noisy


if __name__ == "__main__":
    ar_configs = [
        ("1. Standard Transformer (Softmax+MLP)", dict(arch="standard"), 0.0),
        ("2. All-LLG Softmax (No MLP, Strong γ)", dict(arch="spintronic", coupling="softmax", intra_mode="spin_field", strong_precession=True), 0.0),
        ("3. Local-Exchange-LLG (No QK Routing)", dict(arch="spintronic", coupling="local_exchange", intra_mode="spin_field", strong_precession=True), 0.0),
        ("4. Bilinear-Decay-LLG (p=1, No Softmax)", dict(arch="spintronic", coupling="poly_decay", power=1, use_decay=True, intra_mode="spin_field", strong_precession=True), 0.0),
        ("5. Quartic-Spin-LLG (p=4, No Softmax)", dict(arch="spintronic", coupling="poly_decay", power=4, use_decay=True, intra_mode="spin_field", strong_precession=True), 0.0),
        ("6. Full Spintronic (p=4, 2-bit+Noisy sLLG)", dict(arch="spintronic", coupling="poly_decay", power=4, use_decay=True, intra_mode="spin_field", strong_precession=True, bits=2), 0.20),
    ]

    hists = {}
    clean_res = {}
    noisy_res = {}
    for name, cfg, tr_noise in ar_configs:
        torch.manual_seed(42)
        m = UnifiedLM(AR_VOCAB, block_size=SEQ_LEN, d_model=192, n_heads=4, n_layers=2, **cfg)
        m, h, fc, fn = train_ar(m, name, steps=1200, batch_size=256, lr=2e-3, train_noise=tr_noise)
        hists[name] = h
        clean_res[name] = fc
        noisy_res[name] = fn
        print(f"FINAL {name} | clean={fc['overall']:.1f}% (Far={fc['Far (33-48)']:.1f}%) | noisy(0.2)={fn['overall']:.1f}% (Far={fn['Far (33-48)']:.1f}%)")

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    for name, h in hists.items():
        axes[0].plot(h["step"], h["acc"], marker="o", label=name)
    axes[0].set_title("Exp 3A-1: Multi-Query Associative Recall (16 KV pairs, 8 queries, 2L)")
    axes[0].set_xlabel("Training step")
    axes[0].set_ylabel("Exact-match recall accuracy (%)")
    axes[0].set_ylim(-2, 105)
    axes[0].legend(fontsize=8.5, loc="lower right")
    axes[0].grid(alpha=0.3)

    # Distance breakdown bar chart (Near / Mid / Far)
    short_names = ["Std\nTransf", "All-LLG\nSoftmax", "Local\nExch", "Bilinear\np=1", "Quartic\np=4", "Full Spin\np=4,2b,sLLG"]
    x_pos = np.arange(len(short_names))
    w = 0.25
    near = [clean_res[n]["Near (1-16)"] for n, _, _ in ar_configs]
    mid = [clean_res[n]["Mid (17-32)"] for n, _, _ in ar_configs]
    far = [clean_res[n]["Far (33-48)"] for n, _, _ in ar_configs]
    axes[1].bar(x_pos - w, near, width=w, label="Near (1-16 tok)")
    axes[1].bar(x_pos, mid, width=w, label="Mid (17-32 tok)")
    axes[1].bar(x_pos + w, far, width=w, label="Far (33-48 tok)")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(short_names, fontsize=8.5)
    axes[1].set_ylim(0, 110)
    axes[1].set_title("Exp 3A-2: Needle-in-a-Haystack Accuracy by Retrieval Distance")
    axes[1].set_ylabel("Exact-match accuracy (%)")
    axes[1].legend(fontsize=9)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig("r3a_recall.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("DONE_R3A")
