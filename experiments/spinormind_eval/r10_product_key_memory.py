"""
Tier 2.1 (R10): Differentiable Product-Key Spinor Memory vs Exact Causal N-Gram Hash
on WikiText-103 BPE (Matched Memory Parameter Budget ~4.2M + Synthetic Paraphrase Check).

Directly tests whether SpinorMind's Tier-A Product-Key Memory (Lample et al. 2019) beats
llg-spinor-lm Round 6's exact causal n-gram hash table on real language modeling (WikiText-103
BPE, shared precomputed batches) as well as unseen paraphrases:
  Part A — Real WikiText-103 BPE (800 shared batches, B=24, T=256, ~17M neural + ~4.2M mem):
    1. `su2_pure`        : Pure neural SU(2)+Decay (0 extra memory params)
    2. `su2_ngram_hash`  : SU(2)+Decay + Causal 2/3-gram hash table (16,384 x 256 = 4.19M)
    3. `su2_product_key` : SU(2)+Decay + Differentiable Product-Key Spinor Memory (128x128 = 16,384 x 256 = 4.19M, top-4)
    4. `su2_hybrid`      : SU(2)+Decay + Half Product-Key (96x96=9,216) + Half N-gram (7,168) (= 4.19M)
    5. `llama_ngram`     : Llama+Decay + Exact same N-gram hash table (4.19M, fair control)
    6. `llama_pk`        : Llama+Decay + Exact same Product-Key Memory (4.19M, fair control)
  Part B — Synthetic Unseen-Paraphrase Retrieval Probe (verifying SpinorMind exp21):
    Tests exact n-gram hash vs Product-Key Memory on seen keys vs unseen semantic paraphrases.
"""

import json
import math
import subprocess
import sys
import time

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

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ===========================================================================
# 1. Matched-Budget Memory Modules (4.19M params = 16,384 x 256)
# ===========================================================================

class CausalNGramHashMemory(nn.Module):
    """Strictly causal 2-gram + 3-gram hash embedding lookup (exact Round 6 mechanism)."""
    def __init__(self, d_model: int = 256, n_slots: int = 16384):
        super().__init__()
        self.n_slots = n_slots
        self.table = nn.Embedding(n_slots, d_model)
        nn.init.normal_(self.table.weight, std=0.02)
        self.gate = nn.Parameter(torch.tensor(0.25))

    def forward(self, idx: torch.Tensor, _h: torch.Tensor):
        # Strictly causal: uses (t-1, t) bigram and (t-2, t-1, t) trigram hashes
        p1 = F.pad(idx[:, :-1], (1, 0), value=0)
        p2 = F.pad(idx[:, :-2], (2, 0), value=0)
        h2 = ((p1 * 1000003) ^ (idx * 2654435761)) % self.n_slots
        h3 = ((p2 * 911382323) ^ (p1 * 1000003) ^ (idx * 2654435761)) % self.n_slots
        out = 0.5 * (self.table(h2) + self.table(h3))
        return self.gate * out, torch.tensor(0.0, device=idx.device)


class SpinorProductKeyMemory(nn.Module):
    """Differentiable Product-Key Spinor Memory (Lample et al. 2019 / SpinorMind Tier-A).
    Spherical-normalized sub-keys K1, K2 in R^{M x d_sub} -> M^2 virtual slots, top-k sparse
    readout in O(M * d_sub) instead of O(M^2). Zero extra RAM if values sit cold on NVMe!
    """
    def __init__(self, d_model: int = 256, n_sub: int = 128, d_sub: int = 48, top_k: int = 4, temp: float = 0.15):
        super().__init__()
        self.M = n_sub
        self.n_slots = n_sub * n_sub
        self.d_sub = d_sub
        self.top_k = top_k
        self.temp = temp
        self.q_proj = nn.Linear(d_model, 2 * d_sub, bias=False)
        self.k1 = nn.Parameter(torch.randn(n_sub, d_sub) * 0.1)
        self.k2 = nn.Parameter(torch.randn(n_sub, d_sub) * 0.1)
        self.values = nn.Embedding(self.n_slots, d_model)
        nn.init.normal_(self.values.weight, std=0.02)
        self.gate = nn.Parameter(torch.tensor(0.25))

    def forward(self, _idx: torch.Tensor, h: torch.Tensor):
        B, T, D = h.shape
        q1, q2 = self.q_proj(h).float().chunk(2, dim=-1)  # [B, T, d_sub]
        q1 = F.normalize(q1, dim=-1)
        q2 = F.normalize(q2, dim=-1)
        k1 = F.normalize(self.k1.float(), dim=-1)
        k2 = F.normalize(self.k2.float(), dim=-1)

        s1 = torch.matmul(q1, k1.T)  # [B, T, M]
        s2 = torch.matmul(q2, k2.T)  # [B, T, M]
        # Top-k per half -> k^2 Cartesian pairs -> top-k joint slots
        k_half = min(self.top_k, self.M)
        v1, i1 = torch.topk(s1, k=k_half, dim=-1)  # [B, T, k]
        v2, i2 = torch.topk(s2, k=k_half, dim=-1)
        joint_sc = (v1.unsqueeze(-1) + v2.unsqueeze(-2)).reshape(B, T, k_half * k_half)
        joint_idx = (i1.unsqueeze(-1) * self.M + i2.unsqueeze(-2)).reshape(B, T, k_half * k_half)

        top_sc, top_pos = torch.topk(joint_sc, k=self.top_k, dim=-1)
        slot_ids = torch.gather(joint_idx, -1, top_pos)  # [B, T, top_k]
        weights = F.softmax(top_sc / self.temp, dim=-1)  # [B, T, top_k]

        # Differentiable sparse gather
        vals = self.values(slot_ids).float()  # [B, T, top_k, D]
        out = (weights.unsqueeze(-1) * vals).sum(dim=2).to(h.dtype)

        # Mild entropy load-balancing over sub-key marginals so all centroids stay alive
        p1 = F.softmax(s1 / self.temp, dim=-1).mean(dim=(0, 1))
        p2 = F.softmax(s2 / self.temp, dim=-1).mean(dim=(0, 1))
        lb = ((p1 * p1).sum() + (p2 * p2).sum()) * (self.M * 0.5) - 1.0
        return self.gate * out, lb * 0.01


class HybridPKNGramMemory(nn.Module):
    """Exact same ~4.19M memory budget split between Product-Key (96x96=9,216) + N-Gram (7,168)."""
    def __init__(self, d_model: int = 256):
        super().__init__()
        self.pk = SpinorProductKeyMemory(d_model, n_sub=96, d_sub=48, top_k=4)
        self.ng = CausalNGramHashMemory(d_model, n_slots=7168)

    def forward(self, idx, h):
        o1, lb = self.pk(idx, h)
        o2, _ = self.ng(idx, h)
        return o1 + o2, lb


# ===========================================================================
# 2. Compact Matched SU(2)+Decay vs Llama+Decay LM With Pluggable Memory
# ===========================================================================

class TinyRMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.w


def precompute_rope(T, n_pairs, dev):
    inv = 1.0 / (10000.0 ** (torch.arange(0, n_pairs, device=dev).float() / n_pairs))
    f = torch.outer(torch.arange(T, device=dev).float(), inv)
    return f.cos(), f.sin()


class MemBlock(nn.Module):
    def __init__(self, arch="su2", d=256, n_heads=4):
        super().__init__()
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ffn_in = nn.Linear(d, 1536, bias=False)
        self.ffn_out = nn.Linear(768, d, bias=False)
        if arch == "llama":
            self.n1 = TinyRMSNorm(d)
            self.n2 = TinyRMSNorm(d)
        else:
            self.omega = nn.Parameter(torch.tensor(0.35))
            self.gamma = nn.Parameter(torch.tensor(0.8))
            self.log_p = nn.Parameter(torch.full((n_heads,), math.log(4.0)))
        self.log_r = nn.Parameter(torch.linspace(math.log(0.01), math.log(0.20), n_heads))


class MemoryBenchLM(nn.Module):
    def __init__(self, arch="su2", mem_type="none", vocab=50257, d=256, n_layers=6, n_heads=4):
        super().__init__()
        self.arch = arch
        self.d = d
        self.n_heads = n_heads
        self.dh = d // n_heads
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([MemBlock(arch=arch, d=d, n_heads=n_heads) for _ in range(n_layers)])

        if mem_type == "ngram":
            self.memory = CausalNGramHashMemory(d, n_slots=16384)
        elif mem_type == "pk":
            self.memory = SpinorProductKeyMemory(d, n_sub=128, d_sub=48, top_k=4)
        elif mem_type == "hybrid":
            self.memory = HybridPKNGramMemory(d)
        else:
            self.memory = None

        self.head_norm = TinyRMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight

    @staticmethod
    def _su2_step(x, field, omega, gamma):
        B, T, D = x.shape
        q = F.normalize(x.float().view(B, T, D // 4, 4), dim=-1)
        f = field.float().view(B, T, D // 4, 4)
        u = (omega * f[..., 1:]).clamp(-1.0, 1.0)
        q0, q1, q2, q3 = q.unbind(-1)
        u1, u2, u3 = u.unbind(-1)
        r = F.normalize(torch.stack([
            q0 - u1 * q1 - u2 * q2 - u3 * q3,
            q1 + u1 * q0 + u2 * q3 - u3 * q2,
            q2 - u1 * q3 + u2 * q0 + u3 * q1,
            q3 + u1 * q2 - u2 * q1 + u3 * q0,
        ], dim=-1), dim=-1)
        tang = f - (r * f).sum(dim=-1, keepdim=True) * r
        return F.normalize(r + gamma * tang, dim=-1).view(B, T, D).to(x.dtype)

    def forward(self, idx):
        B, T = idx.shape
        x = self.emb(idx)
        if self.arch == "su2":
            x = F.normalize(x.float().view(B, T, self.d // 4, 4), dim=-1).view(B, T, self.d).to(x.dtype)
        cos, sin = precompute_rope(T, self.dh // 2, idx.device)
        dist = (torch.arange(T, device=idx.device)[:, None] - torch.arange(T, device=idx.device)[None, :]).float()
        causal_mask = dist < 0
        lb_loss = torch.tensor(0.0, device=idx.device)

        for li, blk in enumerate(self.blocks):
            u = blk.n1(x) if self.arch == "llama" else x
            q, k, v = blk.qkv(u).chunk(3, dim=-1)
            q = q.view(B, T, self.n_heads, self.dh).transpose(1, 2)
            k = k.view(B, T, self.n_heads, self.dh).transpose(1, 2)
            v = v.view(B, T, self.n_heads, self.dh).transpose(1, 2)
            c = cos.view(1, 1, T, -1).to(q.dtype)
            s = sin.view(1, 1, T, -1).to(q.dtype)
            q = torch.stack([q[..., 0::2] * c - q[..., 1::2] * s, q[..., 0::2] * s + q[..., 1::2] * c], dim=-1).flatten(-2)
            k = torch.stack([k[..., 0::2] * c - k[..., 1::2] * s, k[..., 0::2] * s + k[..., 1::2] * c], dim=-1).flatten(-2)
            rates = blk.log_r.exp().clamp(0.0, 1.0).view(1, self.n_heads, 1, 1)

            mem_field = None
            if self.memory is not None and li == 2:
                mem_field, lb_loss = self.memory(idx, x)

            if self.arch == "llama":
                scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.dh) - rates * dist.view(1, 1, T, T)
                scores = scores.masked_fill(causal_mask.view(1, 1, T, T), float("-inf"))
                attn = torch.matmul(F.softmax(scores, dim=-1).to(v.dtype), v)
                x = x + blk.proj(attn.transpose(1, 2).contiguous().view(B, T, self.d))
                if mem_field is not None:
                    x = x + mem_field
                h = blk.n2(x)
                g, up = blk.ffn_in(h).chunk(2, dim=-1)
                x = x + blk.ffn_out(F.silu(g) * up)
            else:
                qn = F.normalize(q.float(), dim=-1)
                kn = F.normalize(k.float(), dim=-1)
                sim = (0.5 * (1.0 + torch.matmul(qn, kn.transpose(-2, -1)))).clamp(min=1e-4)
                p = blk.log_p.exp().clamp(1.0, 8.0).view(1, self.n_heads, 1, 1)
                log_w = p * torch.log(sim) - rates * dist.view(1, 1, T, T)
                log_w = log_w.masked_fill(causal_mask.view(1, 1, T, T), float("-inf"))
                w = F.softmax(log_w, dim=-1).to(v.dtype)
                attn = torch.matmul(w, v).transpose(1, 2).contiguous().view(B, T, self.d)
                a_field = blk.proj(attn)
                if mem_field is not None:
                    a_field = a_field + mem_field
                x = self._su2_step(x, a_field, blk.omega, blk.gamma)
                g, up = blk.ffn_in(x).chunk(2, dim=-1)
                x = self._su2_step(x, blk.ffn_out(F.silu(g) * up), blk.omega, blk.gamma)

        return self.head(self.head_norm(x)), lb_loss


# ===========================================================================
# 3. Part B: Synthetic Paraphrase Retrieval Sanity Check (Verifying exp21)
# ===========================================================================

def run_paraphrase_probe():
    print("\n--- PART B: Synthetic Seen vs Unseen Paraphrase Retrieval Probe ---")
    set_seed(42)
    # 256 latent semantic concepts -> each has 4 surface phrasings (3 train, 1 held-out paraphrase)
    # Encoded as noisy projections of the concept vector (simulating contextual embeddings)
    n_concepts, d = 256, 128
    concepts = F.normalize(torch.randn(n_concepts, d, device=DEVICE), dim=-1)
    train_x, train_y, train_ids = [], [], []
    val_x, val_y, val_ids = [], [], []
    for c in range(n_concepts):
        for p in range(4):
            vec = F.normalize(concepts[c] + 0.25 * torch.randn(d, device=DEVICE), dim=-1)
            tok_id = c * 4 + p  # unique surface token ID per phrasing
            if p < 3:
                train_x.append(vec); train_y.append(c); train_ids.append(tok_id)
            else:
                val_x.append(vec); val_y.append(c); val_ids.append(tok_id)
    tx, ty, tid = torch.stack(train_x), torch.tensor(train_y, device=DEVICE), torch.tensor(train_ids, device=DEVICE)
    vx, vy, vid = torch.stack(val_x), torch.tensor(val_y, device=DEVICE), torch.tensor(val_ids, device=DEVICE)

    # 1. Exact ID Hash Table
    hash_tab = nn.Embedding(2048, n_concepts).to(DEVICE)
    opt_h = torch.optim.AdamW(hash_tab.parameters(), lr=5e-2)
    for _ in range(300):
        opt_h.zero_grad()
        loss = F.cross_entropy(hash_tab(tid), ty)
        loss.backward(); opt_h.step()
    with torch.no_grad():
        h_seen = (hash_tab(tid).argmax(-1) == ty).float().mean().item() * 100.0
        h_unseen = (hash_tab(vid).argmax(-1) == vy).float().mean().item() * 100.0

    # 2. Spinor Product-Key Memory (32x32=1,024 slots)
    pk = SpinorProductKeyMemory(d_model=d, n_sub=32, d_sub=32, top_k=4, temp=0.12).to(DEVICE)
    head = nn.Linear(d, n_concepts).to(DEVICE)
    opt_p = torch.optim.AdamW(list(pk.parameters()) + list(head.parameters()), lr=5e-3)
    for _ in range(400):
        opt_p.zero_grad()
        out, lb = pk(tid.unsqueeze(0), tx.unsqueeze(0))
        loss = F.cross_entropy(head(out.squeeze(0)), ty) + lb
        loss.backward(); opt_p.step()
    with torch.no_grad():
        o_s, _ = pk(tid.unsqueeze(0), tx.unsqueeze(0))
        o_u, _ = pk(vid.unsqueeze(0), vx.unsqueeze(0))
        p_seen = (head(o_s.squeeze(0)).argmax(-1) == ty).float().mean().item() * 100.0
        p_unseen = (head(o_u.squeeze(0)).argmax(-1) == vy).float().mean().item() * 100.0

    print(f"  Exact Hash   : Seen={h_seen:5.1f}% | Unseen Paraphrase={h_unseen:5.1f}%")
    print(f"  Product-Key  : Seen={p_seen:5.1f}% | Unseen Paraphrase={p_unseen:5.1f}%")
    return {
        "exact_hash_seen": round(h_seen, 2), "exact_hash_unseen": round(h_unseen, 2),
        "product_key_seen": round(p_seen, 2), "product_key_unseen": round(p_unseen, 2),
    }


def run():
    print("=" * 80)
    print("TIER 2.1 (R10): Product-Key Spinor Memory vs Exact N-Gram Hash (WikiText-103 BPE)")
    print("=" * 80)
    enc = tiktoken.get_encoding("gpt2")
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:16000]")
    dsv = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    tr_ids = torch.tensor(enc.encode("\n".join(t for t in ds["text"] if t.strip())), dtype=torch.long)
    va_ids = torch.tensor(enc.encode("\n".join(t for t in dsv["text"] if t.strip())), dtype=torch.long)
    print(f"[DATA] Train tokens={len(tr_ids):,} | Val tokens={len(va_ids):,}")

    rng = np.random.RandomState(42)
    B, T, steps = 24, 256, 800
    train_starts = [rng.randint(0, len(tr_ids) - T - 1, size=B) for _ in range(steps)]
    val_starts = [rng.randint(0, len(va_ids) - T - 1, size=B) for _ in range(25)]

    def get_batch(ids, starts):
        return (
            torch.stack([ids[s:s + T] for s in starts]).to(DEVICE),
            torch.stack([ids[s + 1:s + T + 1] for s in starts]).to(DEVICE),
        )

    @torch.no_grad()
    def eval_lm(m):
        m.eval()
        tot = 0.0
        for vs in val_starts:
            xb, yb = get_batch(va_ids, vs)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lg, _ = m(xb)
            tot += F.cross_entropy(lg.float().reshape(-1, 50257), yb.reshape(-1)).item()
        return math.exp(tot / len(val_starts))

    configs = [
        ("su2_pure", "su2", "none"),
        ("su2_ngram", "su2", "ngram"),
        ("su2_pk", "su2", "pk"),
        ("su2_hybrid", "su2", "hybrid"),
        ("llama_ngram", "llama", "ngram"),
        ("llama_pk", "llama", "pk"),
    ]
    lm_res = {}
    for name, arch, mtype in configs:
        set_seed(42)
        m = MemoryBenchLM(arch=arch, mem_type=mtype).to(DEVICE)
        n_params = sum(p.numel() for p in m.parameters())
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        scaler = torch.amp.GradScaler("cuda")
        t0 = time.time()
        m.train()
        for st in range(steps):
            xb, yb = get_batch(tr_ids, train_starts[st])
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lg, lb = m(xb)
                loss = F.cross_entropy(lg.float().reshape(-1, 50257), yb.reshape(-1)) + lb
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
        elapsed = time.time() - t0
        ppl = eval_lm(m)
        lm_res[name] = {
            "params": n_params, "val_ppl": round(ppl, 2),
            "tok_s": round((steps * B * T) / elapsed), "time_s": round(elapsed, 1),
        }
        print(f"  [{name:12s}] params={n_params/1e6:5.2f}M | val_PPL={ppl:6.2f} | {lm_res[name]['tok_s']:,} tok/s ({elapsed:.1f}s)")
        del m
        torch.cuda.empty_cache()

    para_res = run_paraphrase_probe()
    results = {"wikitext103_bpe": lm_res, "paraphrase_probe": para_res}
    with open("r10_product_key_memory.json", "w") as f:
        json.dump(results, f, indent=2)

    # 2-panel plot
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=150)
    names = ["su2_pure", "su2_ngram", "su2_pk", "su2_hybrid", "llama_ngram", "llama_pk"]
    lbls = ["SU(2)\nPure", "SU(2)\n+N-Gram", "SU(2)\n+ProdKey", "SU(2)\n+Hybrid", "Llama\n+N-Gram", "Llama\n+ProdKey"]
    cols = ["#9ca3af", "#3b82f6", "#10b981", "#14b8a6", "#6366f1", "#8b5cf6"]
    ppls = [lm_res[n]["val_ppl"] for n in names]
    x = np.arange(len(names))
    bars = axes[0].bar(x, ppls, color=cols)
    for b, v in zip(bars, ppls):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}", ha="center", fontsize=8.5, fontweight="bold")
    axes[0].set_xticks(x); axes[0].set_xticklabels(lbls, fontsize=8.5)
    axes[0].set_ylim(min(ppls) * 0.85, max(ppls) * 1.12)
    axes[0].set_ylabel("WikiText-103 Val PPL (lower better)")
    axes[0].set_title("Real LM: Matched 4.19M Memory Budget")
    axes[0].grid(axis="y", alpha=0.25)

    # Panel 2: Paraphrase probe
    x2 = np.arange(2)
    axes[1].bar(x2 - 0.18, [para_res["exact_hash_seen"], para_res["exact_hash_unseen"]], width=0.35, color="#3b82f6", label="Exact Hash Table")
    axes[1].bar(x2 + 0.18, [para_res["product_key_seen"], para_res["product_key_unseen"]], width=0.35, color="#10b981", label="Product-Key Memory")
    axes[1].set_xticks(x2); axes[1].set_xticklabels(["Seen Phrasings", "Unseen Paraphrases"])
    axes[1].set_ylim(0, 112); axes[1].set_ylabel("Retrieval Accuracy (%)")
    axes[1].set_title("Semantic Generalization Check (exp21)")
    axes[1].grid(axis="y", alpha=0.25); axes[1].legend(fontsize=8.5)

    fig.suptitle("Tier 2.1 (R10): Product-Key Spinor Memory vs Exact N-Gram Hash", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig("r10_product_key_memory.png", bbox_inches="tight")
    print("DONE TIER 2.1 R10 PRODUCT KEY MEMORY")


if __name__ == "__main__":
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'cpu'})")
    run()
