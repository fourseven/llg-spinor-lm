"""
Tier 1.2 (Exp 5B): Upgrading @whyarethis's Flat Inference with SpinorMind Level 4 Ideas
(Pre-RoPE Position-Invariant Clustering + Coherence-Gated Wavefront + Entropy-Adaptive K_dyn)
on Pretrained Qwen/Qwen2.5-1.5B (Zero Training!).

5-Way Controlled Comparison:
  1. `full_kv`                 : Exact full O(t) KV cache (upper bound)
  2. `flat_nyquist_k8`         : @whyarethis baseline (Pi_B Nyquist-masked Q4 centroids, fixed k=8, dyadic g=0.25)
  3. `prerope_full_k8`         : Full 128D Pre-RoPE centroids (no Nyquist mask — k^(0) is ALREADY position-invariant!), fixed k=8
  4. `prerope_wavefront_k12`   : Full 128D Pre-RoPE seeds (top-4) + Coherence-Gated Wavefront Expansion (cos >= 0.55) up to k=12
  5. `prerope_wavefront_adapt` : Pre-RoPE + Entropy-Adaptive K_dyn = clamp(ceil(1.6 * exp(H)), 4, 16) + Coherence Wavefront + Dyadic M_t (-) U_t

Benchmarks:
  - Task A: Adversarial ZERO-HINT Long-Span Retrieval at L=8K & L=16K (300-token function & 260-token spec
            where the answer sits ~8-10 pages below the header with ZERO lexical overlap!)
  - Task B: Standard Multi-Depth NIAH Passkey Recall at L=4K, 8K, 16K (5 depths 10%..90%)
  - Task C: Live Cached Long-Context Perplexity (L=4096, real Python stdlib) + Active KV & Latency
"""

import json
import math
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_ID = "Qwen/Qwen2.5-1.5B"


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    return torch.cat((-x[..., d2:], x[..., :d2]), dim=-1)


def apply_rope_pos(x: torch.Tensor, pos: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    freqs = pos.float().unsqueeze(-1) * inv_freq.float()
    emb = torch.cat((freqs, freqs), dim=-1)
    return (x * emb.cos().to(x.dtype)) + (rotate_half(x) * emb.sin().to(x.dtype))


def uniform_quantize(x: torch.Tensor, bits: int, dim: int = -1) -> torch.Tensor:
    levels = float((1 << bits) - 1)
    xf = x.float()
    x_min = xf.amin(dim=dim, keepdim=True)
    x_max = xf.amax(dim=dim, keepdim=True)
    delta = (x_max - x_min) / levels
    safe_delta = torch.where(delta > 1e-8, delta, torch.ones_like(delta))
    q = torch.floor((xf - x_min) / safe_delta + 0.5).clamp(0.0, levels)
    return torch.where(delta > 1e-8, q * delta + x_min, xf).to(x.dtype)


def build_nyquist_mask(inv_freq: torch.Tensor, B: int) -> torch.Tensor:
    keep_half = (inv_freq.float() * float(B - 1) < (0.5 * math.pi)).float()
    return torch.cat([keep_half, keep_half], dim=-1)


class WavefrontFlatCache:
    """Per-layer 3-Tier Flat Inference KV Cache supporting Nyquist vs Pre-RoPE centroids,
    Coherence-Gated Wavefront Expansion, and Entropy-Adaptive K_dyn."""

    def __init__(
        self,
        n_kv_heads: int,
        head_dim: int,
        inv_freq: torch.Tensor,
        mode: str = "prerope_wavefront_adapt",
        S: int = 4,
        B: int = 32,
        W_B: int = 8,
        k_pages: int = 8,
        k_min: int = 4,
        k_max: int = 16,
        coh_thresh: float = 0.55,
        g_var: float = 0.25,
        device: str = DEVICE,
        dtype: torch.dtype = torch.float16,
    ):
        self.H_kv = n_kv_heads
        self.d = head_dim
        self.inv_freq = inv_freq.to(device=device, dtype=torch.float32)
        self.pi_mask = build_nyquist_mask(self.inv_freq, B).to(device=device, dtype=torch.float32)
        self.mode = mode
        self.S = S
        self.B = B
        self.W_B = W_B
        self.k_pages = k_pages
        self.k_min = k_min
        self.k_max = k_max
        self.coh_thresh = coh_thresh
        self.g_var = g_var
        self.device = device
        self.dtype = dtype

        self.total_tokens = 0
        self.full_k0 = None
        self.full_v = None
        self.sink_k0 = torch.empty((n_kv_heads, 0, head_dim), device=device, dtype=dtype)
        self.sink_v = torch.empty((n_kv_heads, 0, head_dim), device=device, dtype=dtype)
        self.win_k0 = torch.empty((n_kv_heads, 0, head_dim), device=device, dtype=dtype)
        self.win_v = torch.empty((n_kv_heads, 0, head_dim), device=device, dtype=dtype)
        self.win_start_pos = S

        self.n_pages = 0
        self.page_centroids = []   # [H_kv, d] fp16 (query scoring descriptor)
        self.page_unit_mean = []   # [H_kv, d] fp32 normalized mean k0 for wavefront coherence cos
        self.page_k_q3 = []
        self.page_v_q3 = []
        self.page_mu_k = []
        self.page_mu_v = []
        self.page_mu_p = []
        self.page_mu_k2 = []
        self.dyadic_stack = []

        self._cache_valid = False
        self.last_k_selected = 0

    def _invalidate(self):
        self._cache_valid = False

    def _ensure_caches(self):
        if self._cache_valid:
            return
        self._centroids = torch.stack(self.page_centroids, dim=0).float()       # [P, H_kv, d]
        self._unit_mean = torch.stack(self.page_unit_mean, dim=1)               # [H_kv, P, d]
        # Adjacent page cosine similarity: cos(page p, page p+1), shape [H_kv, P-1]
        if self.n_pages >= 2:
            self._adj_cos = (self._unit_mean[:, :-1, :] * self._unit_mean[:, 1:, :]).sum(dim=-1)
        else:
            self._adj_cos = torch.empty((self.H_kv, 0), device=self.device)
        self._k_q3 = torch.stack(self.page_k_q3, dim=1)                         # [H_kv, P, B, d]
        self._v_q3 = torch.stack(self.page_v_q3, dim=1)
        self._mu_k = torch.stack(self.page_mu_k, dim=1)                         # [H_kv, P, d]
        self._mu_v = torch.stack(self.page_mu_v, dim=1)
        self._mu_p = torch.tensor(self.page_mu_p, device=self.device, dtype=torch.float32)
        self._mu_k2 = torch.stack(self.page_mu_k2, dim=1)
        if self.dyadic_stack:
            self._dyadic = (
                torch.tensor([n["start_p"] for n in self.dyadic_stack], device=self.device, dtype=torch.long),
                torch.tensor([n["end_p"] for n in self.dyadic_stack], device=self.device, dtype=torch.long),
                torch.tensor([float(n["m"]) for n in self.dyadic_stack], device=self.device, dtype=torch.float32),
                torch.stack([n["S_k"] for n in self.dyadic_stack], dim=1),
                torch.stack([n["S_v"] for n in self.dyadic_stack], dim=1),
                torch.tensor([n["S_p"] for n in self.dyadic_stack], device=self.device, dtype=torch.float32),
                torch.stack([n["S_k2"] for n in self.dyadic_stack], dim=1),
            )
        else:
            self._dyadic = None
        self._cache_valid = True

    def _evict_oldest_page(self):
        B = self.B
        pk = self.win_k0[:, :B, :]
        pv = self.win_v[:, :B, :]
        p_start = self.win_start_pos
        self.win_k0 = self.win_k0[:, B:, :].contiguous()
        self.win_v = self.win_v[:, B:, :].contiguous()
        self.win_start_pos += B

        pk_f = pk.float()
        # Unit mean pre-RoPE key across page (position-invariant coherence vector!)
        unit_m = F.normalize(pk_f.mean(dim=1), dim=-1, eps=1e-6)
        self.page_unit_mean.append(unit_m)

        if self.mode == "flat_nyquist_k8":
            u = pk_f * self.pi_mask.view(1, 1, self.d)
            u_norm = u.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            c_raw = (u_norm.mean(dim=1) * F.normalize(u.mean(dim=1), dim=-1, eps=1e-6)).view(self.H_kv, -1, 16)
            centroid = uniform_quantize(c_raw, bits=4, dim=-1).view(self.H_kv, self.d) * self.pi_mask.view(1, self.d)
        else:
            # Full 128D Pre-RoPE page descriptor (NO Nyquist mask — preserves all semantic channels!)
            u_norm = pk_f.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            c_raw = (u_norm.mean(dim=1) * unit_m).view(self.H_kv, -1, 16)
            centroid = uniform_quantize(c_raw, bits=4, dim=-1).view(self.H_kv, self.d)

        self.page_centroids.append(centroid.to(self.dtype))
        self.page_k_q3.append(uniform_quantize(pk, bits=3, dim=-2))
        self.page_v_q3.append(uniform_quantize(pv, bits=3, dim=-1))

        S_k = pk_f.sum(dim=1)
        S_v = pv.float().sum(dim=1)
        S_p = float(B * p_start + (B * (B - 1)) // 2)
        S_k2 = (pk_f * pk_f).sum(dim=1)
        self.page_mu_k.append(S_k)
        self.page_mu_v.append(S_v)
        self.page_mu_p.append(S_p)
        self.page_mu_k2.append(S_k2)

        page_id = self.n_pages
        self.n_pages += 1

        node = {
            "level": 0, "start_p": page_id, "end_p": page_id + 1, "m": B,
            "S_k": S_k.clone(), "S_v": S_v.clone(), "S_p": S_p, "S_k2": S_k2.clone(),
        }
        self.dyadic_stack.append(node)
        while len(self.dyadic_stack) >= 2 and self.dyadic_stack[-1]["level"] == self.dyadic_stack[-2]["level"]:
            n2 = self.dyadic_stack.pop()
            n1 = self.dyadic_stack.pop()
            self.dyadic_stack.append({
                "level": n1["level"] + 1, "start_p": n1["start_p"], "end_p": n2["end_p"],
                "m": n1["m"] + n2["m"],
                "S_k": n1["S_k"] + n2["S_k"], "S_v": n1["S_v"] + n2["S_v"],
                "S_p": n1["S_p"] + n2["S_p"], "S_k2": n1["S_k2"] + n2["S_k2"],
            })
        self._invalidate()

    def append_tokens(self, k0: torch.Tensor, v: torch.Tensor):
        L = k0.shape[1]
        if self.mode == "full_kv":
            self.full_k0 = k0.contiguous() if self.full_k0 is None else torch.cat([self.full_k0, k0], dim=1)
            self.full_v = v.contiguous() if self.full_v is None else torch.cat([self.full_v, v], dim=1)
            self.total_tokens += L
            return

        idx = 0
        if self.sink_k0.shape[1] < self.S:
            take = min(self.S - self.sink_k0.shape[1], L)
            self.sink_k0 = torch.cat([self.sink_k0, k0[:, :take, :]], dim=1)
            self.sink_v = torch.cat([self.sink_v, v[:, :take, :]], dim=1)
            idx = take
        if idx < L:
            self.win_k0 = torch.cat([self.win_k0, k0[:, idx:, :]], dim=1)
            self.win_v = torch.cat([self.win_v, v[:, idx:, :]], dim=1)
            new_total = self.total_tokens + L
            t_last = new_total - 1
            if t_last >= self.S:
                q_blocks = (t_last - self.S) // self.B + 1
                target_evicted = max(0, q_blocks - self.W_B)
                while self.n_pages < target_evicted:
                    self._evict_oldest_page()
        self.total_tokens += L

    def _select_pages_wavefront(self, page_scores: torch.Tensor) -> torch.Tensor:
        """Select pages per KV head using Coherence-Gated Wavefront Expansion + optional Entropy-Adaptive K_dyn.
        Returns sorted page index tensor [H_kv, k_sel] (padded to max k_sel across heads if adaptive).
        """
        H_kv, P = page_scores.shape
        if self.mode in ("flat_nyquist_k8", "prerope_full_k8"):
            k_sel = min(self.k_pages, P)
            top_idx = torch.topk(page_scores, k=k_sel, dim=-1).indices
            top_idx, _ = torch.sort(top_idx, dim=-1)
            self.last_k_selected = k_sel
            return top_idx

        # Compute per-head page budget K_dyn
        if self.mode == "prerope_wavefront_adapt":
            # Boltzmann resonance entropy over top-32 candidate pages
            m_cand = min(32, P)
            top_sc = torch.topk(page_scores, k=m_cand, dim=-1).values / math.sqrt(self.d)
            probs = F.softmax(top_sc, dim=-1)
            ent = -(probs * probs.clamp_min(1e-9).log()).sum(dim=-1)  # [H_kv]
            k_dyn_list = [
                int(min(P, max(self.k_min, min(self.k_max, math.ceil(1.2 * math.exp(float(e)))))))
                for e in ent.tolist()
            ]
        else:
            k_dyn_list = [min(P, 12)] * H_kv

        # Round-Robin Coherence-Gated Wavefront Expansion on CPU (H_kv=2, P<=512 -> <50us!)
        scores_cpu = page_scores.detach().cpu().numpy()
        adj_cpu = self._adj_cos.detach().cpu().numpy()  # [H_kv, P-1]
        selected_per_head = []
        for h in range(H_kv):
            budget = k_dyn_list[h]
            n_seeds = min(4, budget, P)
            seeds = np.argpartition(-scores_cpu[h], n_seeds - 1)[:n_seeds]
            seeds = seeds[np.argsort(-scores_cpu[h, seeds])].tolist()
            chosen = []
            seen = set()
            # Fronts: each seed surfs forward (and 1 step backward) along contiguous coherent pages!
            fronts = []
            for s in seeds:
                if s not in seen and len(chosen) < budget:
                    seen.add(s)
                    chosen.append(s)
                    # Include immediate forward page if coherent (functions/specs flow forward!)
                    fronts.append([s, s, 0])  # [seed, cur_fwd, bwd_done]

            # Round-robin wavefront expansion: prioritize forward surfing along coherent spans
            made_progress = True
            while len(chosen) < budget and made_progress:
                made_progress = False
                for fr in fronts:
                    if len(chosen) >= budget:
                        break
                    cur = fr[1]
                    # Surf forward along document order while adjacent pre-RoPE cosine >= coh_thresh
                    # (or unconditionally 1 page forward for the top-2 seeds so multi-line functions never clip!)
                    if cur + 1 < P and (cur + 1) not in seen:
                        is_top_seed_first_hop = (cur == fr[0]) and (fr[0] in seeds[:2])
                        if is_top_seed_first_hop or adj_cpu[h, cur] >= self.coh_thresh:
                            nxt = cur + 1
                            seen.add(nxt)
                            chosen.append(nxt)
                            fr[1] = nxt
                            made_progress = True
                            continue
                    # Also allow 1 page backward if coherent
                    if fr[2] == 0 and fr[0] - 1 >= 0 and (fr[0] - 1) not in seen:
                        fr[2] = 1
                        if adj_cpu[h, fr[0] - 1] >= self.coh_thresh:
                            prv = fr[0] - 1
                            seen.add(prv)
                            chosen.append(prv)
                            made_progress = True

            # Fill any remaining budget with next highest-scoring unvisited pages
            if len(chosen) < budget:
                order = np.argsort(-scores_cpu[h])
                for p in order:
                    pi = int(p)
                    if pi not in seen:
                        seen.add(pi)
                        chosen.append(pi)
                        if len(chosen) >= budget:
                            break
            chosen.sort()
            selected_per_head.append(chosen)

        # Pad to uniform width across the 2 KV heads if needed (masking unused slots cleanly via dedup -> simpler: pad with max_k using budget=max(k_dyn_list))
        max_k = max(len(c) for c in selected_per_head)
        for h in range(H_kv):
            if len(selected_per_head[h]) < max_k:
                seen = set(selected_per_head[h])
                for p in np.argsort(-scores_cpu[h]):
                    pi = int(p)
                    if pi not in seen:
                        selected_per_head[h].append(pi)
                        seen.add(pi)
                        if len(selected_per_head[h]) == max_k:
                            break
                selected_per_head[h].sort()
        self.last_k_selected = max_k
        return torch.tensor(selected_per_head, device=self.device, dtype=torch.long)

    def active_kv_tokens(self) -> int:
        if self.mode == "full_kv":
            return self.total_tokens
        hot = self.sink_k0.shape[1] + self.win_k0.shape[1]
        k_use = self.last_k_selected if self.last_k_selected > 0 else min(self.k_pages, self.n_pages)
        return hot + k_use * self.B + len(self.dyadic_stack)

    def decode_attention(self, q0: torch.Tensor) -> torch.Tensor:
        H_q, d = q0.shape
        H_kv = self.H_kv
        G = H_q // H_kv
        t = self.total_tokens - 1
        scale = 1.0 / math.sqrt(d)

        if self.mode == "full_kv":
            pos = torch.arange(self.total_tokens, device=self.device, dtype=torch.float32)
            qt = apply_rope_pos(q0, torch.tensor(float(t), device=self.device), self.inv_freq)
            kt = apply_rope_pos(self.full_k0, pos.view(1, -1), self.inv_freq)
            scores = torch.einsum("hd,htd->ht", qt.float(), kt.repeat_interleave(G, dim=0).float()) * scale
            probs = F.softmax(scores, dim=-1).to(self.dtype)
            return torch.einsum("ht,htd->hd", probs, self.full_v.repeat_interleave(G, dim=0))

        if self.n_pages == 0:
            k_hot = torch.cat([self.sink_k0, self.win_k0], dim=1)
            v_hot = torch.cat([self.sink_v, self.win_v], dim=1)
            L_hot = k_hot.shape[1]
            vpos = torch.arange(L_hot, device=self.device, dtype=torch.float32)
            qt = apply_rope_pos(q0, torch.tensor(float(L_hot - 1), device=self.device), self.inv_freq)
            kt = apply_rope_pos(k_hot, vpos.view(1, -1), self.inv_freq)
            scores = torch.einsum("hd,htd->ht", qt.float(), kt.repeat_interleave(G, dim=0).float()) * scale
            probs = F.softmax(scores, dim=-1).to(self.dtype)
            return torch.einsum("ht,htd->hd", probs, v_hot.repeat_interleave(G, dim=0))

        self._ensure_caches()
        q_g = q0.view(H_kv, G, d).float()
        raw_scores = torch.einsum("hgd,phd->hgp", q_g, self._centroids)
        page_scores = raw_scores.max(dim=1).values  # [H_kv, P]
        top_idx = self._select_pages_wavefront(page_scores)  # [H_kv, k_sel]
        k_sel = top_idx.shape[1]

        idx_exp = top_idx.unsqueeze(-1).unsqueeze(-1).expand(H_kv, k_sel, self.B, d)
        ret_k0 = torch.gather(self._k_q3, 1, idx_exp).reshape(H_kv, k_sel * self.B, d)
        ret_v = torch.gather(self._v_q3, 1, idx_exp).reshape(H_kv, k_sel * self.B, d)

        k_exact = torch.cat([self.sink_k0, ret_k0, self.win_k0], dim=1)
        v_exact = torch.cat([self.sink_v, ret_v, self.win_v], dim=1)
        L_ex = k_exact.shape[1]
        vpos = torch.arange(L_ex, device=self.device, dtype=torch.float32)
        qt_virt = apply_rope_pos(q0, torch.tensor(float(L_ex - 1), device=self.device), self.inv_freq)
        kt_virt = apply_rope_pos(k_exact, vpos.view(1, -1), self.inv_freq)
        logits_ex = torch.einsum("hgd,hld->hgl", qt_virt.view(H_kv, G, d).float(), kt_virt.float()) * scale

        # Exact Dyadic Subtraction M_t (-) U_t (zero double-counting!)
        sp_t, ep_t, m_base, Sk_base, Sv_base, Sp_base, Sk2_base = self._dyadic
        S_m = len(self.dyadic_stack)
        ti = top_idx.unsqueeze(1)
        in_b = ((ti >= sp_t.view(1, -1, 1)) & (ti < ep_t.view(1, -1, 1))).float()
        ti_d = top_idx.unsqueeze(-1).expand(H_kv, k_sel, d)

        m_rem = m_base.unsqueeze(0) - in_b.sum(dim=-1) * float(self.B)
        Sk_rem = Sk_base - torch.einsum("hsr,hrd->hsd", in_b, torch.gather(self._mu_k, 1, ti_d))
        Sv_rem = Sv_base - torch.einsum("hsr,hrd->hsd", in_b, torch.gather(self._mu_v, 1, ti_d))
        Sp_rem = Sp_base.unsqueeze(0) - torch.einsum("hsr,hr->hs", in_b, self._mu_p[top_idx])
        Sk2_rem = Sk2_base - torch.einsum("hsr,hrd->hsd", in_b, torch.gather(self._mu_k2, 1, ti_d))

        valid_b = m_rem > 0.5
        safe_m = torch.where(valid_b, m_rem, torch.ones_like(m_rem))
        k_bar = Sk_rem / safe_m.unsqueeze(-1)
        v_bar = (Sv_rem / safe_m.unsqueeze(-1)).to(self.dtype)
        p_bar = Sp_rem / safe_m

        rel_pos = (float(t) - p_bar).unsqueeze(1)
        q_tilde = apply_rope_pos(q_g.unsqueeze(2).expand(H_kv, G, S_m, d), rel_pos.expand(H_kv, G, S_m), self.inv_freq)
        dot_sum = (q_tilde * k_bar.unsqueeze(1)).sum(dim=-1) * scale

        var_b = (Sk2_rem / safe_m.unsqueeze(-1) - k_bar * k_bar).clamp_min(0.0)
        delta_b = ((self.g_var / (2.0 * d)) * ((q_tilde * q_tilde) * var_b.unsqueeze(1)).sum(dim=-1)).clamp(max=10.0)
        logits_sum = torch.log(safe_m).unsqueeze(1) + dot_sum + delta_b
        logits_sum = torch.where(valid_b.unsqueeze(1), logits_sum, torch.full_like(logits_sum, float("-inf")))

        all_probs = F.softmax(torch.cat([logits_ex, logits_sum], dim=-1), dim=-1).to(self.dtype)
        out = (
            torch.einsum("hgl,hld->hgd", all_probs[:, :, :L_ex], v_exact)
            + torch.einsum("hgs,hsd->hgd", all_probs[:, :, L_ex:], v_bar)
        )
        return out.reshape(H_q, d)


class WavefrontQwenRunner:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.n_layers = len(model.model.layers)
        self.H_q = model.config.num_attention_heads
        self.H_kv = model.config.num_key_value_heads
        self.d = model.config.hidden_size // self.H_q
        self.inv_freq = model.model.rotary_emb.inv_freq.to(DEVICE).float()
        self._orig_forwards = [layer.self_attn.forward for layer in model.model.layers]
        self.caches = None

    def _install(self, mode, **cfg):
        self.caches = [
            WavefrontFlatCache(self.H_kv, self.d, self.inv_freq, mode=mode, **cfg)
            for _ in range(self.n_layers)
        ]
        for l_idx, layer in enumerate(self.model.model.layers):
            attn = layer.self_attn
            cache = self.caches[l_idx]

            def make_fwd(attn_mod, cache_obj):
                def custom_forward(hidden_states, position_embeddings=None, attention_mask=None, **kwargs):
                    bsz, q_len, _ = hidden_states.shape
                    q0 = attn_mod.q_proj(hidden_states).view(1, q_len, self.H_q, self.d).transpose(1, 2)
                    k0 = attn_mod.k_proj(hidden_states).view(1, q_len, self.H_kv, self.d).transpose(1, 2)
                    v = attn_mod.v_proj(hidden_states).view(1, q_len, self.H_kv, self.d).transpose(1, 2)
                    if q_len == 1:
                        cache_obj.append_tokens(k0[0], v[0])
                        y = cache_obj.decode_attention(q0[0, :, 0, :])
                        return attn_mod.o_proj(y.reshape(1, 1, self.H_q * self.d)), None
                    start_pos = cache_obj.total_tokens
                    cache_obj.append_tokens(k0[0], v[0])
                    pos = torch.arange(start_pos, start_pos + q_len, device=hidden_states.device, dtype=torch.float32)
                    qt = apply_rope_pos(q0, pos.view(1, 1, -1), self.inv_freq)
                    kt = apply_rope_pos(k0, pos.view(1, 1, -1), self.inv_freq)
                    G = self.H_q // self.H_kv
                    out = F.scaled_dot_product_attention(
                        qt, kt.repeat_interleave(G, dim=1), v.repeat_interleave(G, dim=1), is_causal=True
                    )
                    return attn_mod.o_proj(out.transpose(1, 2).contiguous().view(1, q_len, self.H_q * self.d)), None
                return custom_forward

            attn.forward = make_fwd(attn, cache)

    def _restore(self):
        for layer, orig in zip(self.model.model.layers, self._orig_forwards):
            layer.self_attn.forward = orig
        self.caches = None
        torch.cuda.empty_cache()

    @torch.no_grad()
    def generate(self, prompt_ids: torch.Tensor, max_new: int, mode: str, **cfg):
        self._install(mode, **cfg)
        try:
            L = prompt_ids.shape[1]
            self.model(prompt_ids[:, :L - 1], use_cache=False)
            torch.cuda.synchronize()
            t0 = time.time()
            cur = prompt_ids[:, L - 1:L]
            gen = []
            kv_counts = []
            for _ in range(max_new):
                logits = self.model(cur, use_cache=False).logits[0, -1]
                nxt = int(logits.argmax().item())
                gen.append(nxt)
                kv_counts.append(float(np.mean([c.active_kv_tokens() for c in self.caches])))
                cur = torch.tensor([[nxt]], device=DEVICE, dtype=torch.long)
            torch.cuda.synchronize()
            ms_tok = (time.time() - t0) * 1000.0 / max_new
            return self.tokenizer.decode(gen, skip_special_tokens=True), ms_tok, float(np.mean(kv_counts))
        finally:
            self._restore()

    @torch.no_grad()
    def eval_ppl(self, token_ids: torch.Tensor, eval_tail: int, mode: str, **cfg):
        self._install(mode, **cfg)
        try:
            L = token_ids.shape[1]
            pre = L - eval_tail
            self.model(token_ids[:, :pre - 1], use_cache=False)
            nll = 0.0
            kv_counts = []
            torch.cuda.synchronize()
            t0 = time.time()
            for i in range(pre - 1, L - 1):
                logits = self.model(token_ids[:, i:i + 1], use_cache=False).logits[0, -1].float()
                nll += F.cross_entropy(logits.unsqueeze(0), token_ids[0, i + 1:i + 2]).item()
                kv_counts.append(float(np.mean([c.active_kv_tokens() for c in self.caches])))
            torch.cuda.synchronize()
            return math.exp(nll / eval_tail), (time.time() - t0) * 1000.0 / eval_tail, float(np.mean(kv_counts))
        finally:
            self._restore()


# Adversarial Zero-Hint Long-Span Needles (from SpinorMind's bench_v6_adaptive_ab.py pattern)
NEEDLE_LONG_FUNC = """
# file: settlement/quantum_ledger.py
def reconcile_quantum_settlement(ledger_id: str, epoch_hash: str, quorum_nodes: list):
    \"\"\"Executes multi-stage Byzantine ledger reconciliation across regional validators.\"\"\"
    staged_entries = []
    running_digest = 0x5A3C19E7
    for idx, node in enumerate(quorum_nodes):
        weight = int(node.get("stake_weight", 1))
        latency = float(node.get("rtt_ms", 12.5))
        if weight <= 0 or latency > 450.0:
            continue
        signature_ok = bool(node.get("ed25519_verified", False))
        if not signature_ok:
            continue
        epoch_mix = ((idx + 17) * 2654435761) & 0xFFFFFFFF
        running_digest = (running_digest ^ epoch_mix ^ (weight << 3)) & 0xFFFFFFFF
        staged_entries.append((node["node_id"], weight, running_digest))

    total_stake = sum(item[1] for item in staged_entries)
    threshold_stake = int(total_stake * 0.67) + 1
    verified_buckets = {}
    for nid, w, dig in staged_entries:
        bucket = dig & 0x0F
        verified_buckets[bucket] = verified_buckets.get(bucket, 0) + w

    dominant_bucket, dominant_weight = -1, -1
    for b_id, b_w in verified_buckets.items():
        if b_w > dominant_weight:
            dominant_weight, dominant_bucket = b_w, b_id

    drift_counter = sum(1 for _, _, dig in staged_entries if (dig & 0x0F) != dominant_bucket)
    if dominant_weight >= threshold_stake and drift_counter == 0:
        return ("COMMITTED", dominant_weight, True)

    # Fallback path when consensus diverges:
    return ("SIGMA-4419", 9031, False)
"""

NEEDLE_LONG_SPEC = """
# file: docs/helios9_phase_lock.md
## PROTOCOL SPEC: HELIOS-9 PHASE LOCK CONTROLLER

Section 1. Overview and Thermal Isolation.
The primary oscillator bank operates across four redundant crystal cavities mounted inside a
vacuum-jacketed aluminum enclosure. Continuous phase telemetry is sampled at sub-millisecond
intervals and forwarded through dual optical transceivers to avoid ground-loop noise coupling
across adjacent rack shelves. Under nominal operating conditions, ambient thermal gradients
remain bounded below two tenths of a degree Celsius per hour, allowing standard proportional
integral feedback loops to maintain clean synchronization without manual operator intervention.

Section 2. Ring Bus Synchronization and Skew Dampening.
When upstream reference frames arrive out of order due to fiber switching events, the ingress
filter applies a monotonic median window across the most recent sixteen timestamps. Any frame
exhibiting a step discontinuity greater than four sigma is quarantined in the diagnostic buffer
while the secondary oscillator preserves local continuity for downstream telemetry consumers.
Operators must never reset the primary phase accumulator during live traffic drain windows,
because abrupt counter truncation induces cascading checksum mismatches across regional nodes.

Section 3. Failsafe Shutdown.
When sustained oscillator skew exceeds hardware tolerances for three consecutive telemetry epochs,
the watchdog halts the controller and emits code 4285 on channel RELAY-DELTA-19.
"""


def load_haystack_text(min_chars=260_000):
    root = os.path.dirname(os.__file__)
    chunks = []
    tot = 0
    for dp, _, fns in sorted(os.walk(root)):
        if "__pycache__" in dp or "test" in dp.lower():
            continue
        for fn in sorted(fns):
            if not fn.endswith(".py"):
                continue
            try:
                txt = open(os.path.join(dp, fn), encoding="utf-8", errors="ignore").read()
            except Exception:
                continue
            if 1500 < len(txt) < 40000:
                chunks.append(f"# --- {fn} ---\n{txt}\n")
                tot += len(txt)
                if tot >= min_chars:
                    return "\n".join(chunks)
    return "\n".join(chunks)


def run():
    print("=" * 80)
    print(f"TIER 1.2 (EXP 5B): Pre-RoPE Wavefront & Adaptive Flat Inference on {MODEL_ID}")
    print("=" * 80)
    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(DEVICE).eval()
    runner = WavefrontQwenRunner(model, tokenizer)

    hay_ids = tokenizer.encode(load_haystack_text(), add_special_tokens=False)
    print(f"[DATA] Harvested {len(hay_ids):,} haystack tokens from Python stdlib")

    modes = [
        "full_kv",
        "flat_nyquist_k8",
        "prerope_full_k8",
        "prerope_wavefront_k12",
        "prerope_wavefront_adapt",
    ]
    results = {"model": MODEL_ID, "modes": modes, "zero_hint": {}, "niah": {}, "ppl_4096": {}}

    # ---- TASK A: Adversarial Zero-Hint Long-Span Retrieval at L=8K & L=16K ----
    print("\n--- TASK A: Adversarial Zero-Hint Long-Span Retrieval (L=8K, 16K) ---")
    long_cases = [
        (
            "long_func",
            NEEDLE_LONG_FUNC,
            "\n\nQuestion: In `reconcile_quantum_settlement` above, what exact 3-tuple is returned on the fallback path when consensus diverges? Answer:",
            ["SIGMA-4419", "9031"],
        ),
        (
            "long_spec",
            NEEDLE_LONG_SPEC,
            "\n\nQuestion: In the HELIOS-9 PHASE LOCK CONTROLLER protocol spec above, what exact code and channel does the watchdog emit during failsafe shutdown? Answer:",
            ["4285", "RELAY-DELTA-19"],
        ),
    ]
    for L_target in (8192, 16384):
        results["zero_hint"][str(L_target)] = {}
        depths = [0.15, 0.45, 0.75]
        for mode in modes:
            hits, tot = 0, 0
            kvs, mss = [], []
            for cname, n_txt, q_txt, must_have in long_cases:
                n_ids = tokenizer.encode(n_txt, add_special_tokens=False)
                q_ids = tokenizer.encode(q_txt, add_special_tokens=False)
                hay_len = L_target - len(n_ids) - len(q_ids)
                for frac in depths:
                    ins = int(hay_len * frac)
                    seq = hay_ids[:ins] + n_ids + hay_ids[ins:hay_len] + q_ids
                    inp = torch.tensor([seq], device=DEVICE, dtype=torch.long)
                    gen_txt, ms_tok, avg_kv = runner.generate(inp, max_new=24, mode=mode)
                    ok = all(tok in gen_txt for tok in must_have)
                    hits += int(ok)
                    tot += 1
                    kvs.append(avg_kv)
                    mss.append(ms_tok)
            pct = round(hits / tot * 100.0, 1)
            results["zero_hint"][str(L_target)][mode] = {
                "hits": hits, "total": tot, "pct": pct,
                "avg_kv": round(float(np.mean(kvs)), 1),
                "ms_tok": round(float(np.mean(mss)), 1),
            }
            print(f"  [ZeroHint L={L_target:5d}] {mode:24s}: {hits}/{tot} ({pct:5.1f}%) | avg_KV={np.mean(kvs):6.1f} | {np.mean(mss):5.1f} ms/tok")

    # ---- TASK B: Standard Multi-Depth NIAH (L=4K, 8K, 16K, 5 depths) ----
    print("\n--- TASK B: Standard Multi-Depth NIAH (L=4K, 8K, 16K, 5 depths) ---")
    depths5 = [0.10, 0.30, 0.50, 0.70, 0.90]
    passkeys = ["749218", "391845", "620493", "854127", "218639"]
    for L_target in (4096, 8192, 16384):
        results["niah"][str(L_target)] = {}
        for mode in modes:
            hits = 0
            kvs = []
            for di, (frac, pk) in enumerate(zip(depths5, passkeys)):
                n_ids = tokenizer.encode(f"\n# IMPORTANT AUDIT NOTE: The secret vault passkey is {pk}.\n", add_special_tokens=False)
                q_ids = tokenizer.encode("\n# Question: What is the secret vault passkey mentioned in the audit note above?\n# Answer: The secret vault passkey is ", add_special_tokens=False)
                hay_len = L_target - len(n_ids) - len(q_ids)
                ins = int(hay_len * frac)
                off = di * 200
                seq = hay_ids[off:off + ins] + n_ids + hay_ids[off + ins:off + hay_len] + q_ids
                inp = torch.tensor([seq], device=DEVICE, dtype=torch.long)
                gen_txt, _, avg_kv = runner.generate(inp, max_new=10, mode=mode)
                hits += int(pk in gen_txt)
                kvs.append(avg_kv)
            pct = round(hits / len(depths5) * 100.0, 1)
            results["niah"][str(L_target)][mode] = {"hits": hits, "total": 5, "pct": pct, "avg_kv": round(float(np.mean(kvs)), 1)}
            print(f"  [NIAH     L={L_target:5d}] {mode:24s}: {hits}/5 ({pct:5.1f}%) | avg_KV={np.mean(kvs):6.1f}")

    # ---- TASK C: Live Cached Long-Context PPL @ L=4096 ----
    print("\n--- TASK C: Live Cached Long-Context Perplexity (L=4096, tail=128) ---")
    ppl_seq = torch.tensor([hay_ids[20000:20000 + 4096]], device=DEVICE, dtype=torch.long)
    for mode in modes:
        ppl, ms_tok, avg_kv = runner.eval_ppl(ppl_seq, eval_tail=128, mode=mode)
        results["ppl_4096"][mode] = {"ppl": round(ppl, 3), "ms_tok": round(ms_tok, 1), "avg_kv": round(avg_kv, 1)}
        print(f"  [PPL 4096] {mode:24s}: PPL={ppl:6.3f} | avg_KV={avg_kv:6.1f} | {ms_tok:5.1f} ms/tok")

    with open("exp5b_prerope_wavefront.json", "w") as f:
        json.dump(results, f, indent=2)

    # 3-panel plot
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=150)
    labels = ["Full KV", "Nyquist\nk=8", "PreRoPE\nk=8", "PreRoPE+\nWave k=12", "PreRoPE+\nWave Adapt"]
    colors = ["#111827", "#6b7280", "#3b82f6", "#10b981", "#8b5cf6"]
    x = np.arange(len(modes))

    # Panel 1: Zero-Hint Long-Span (8K & 16K)
    w = 0.36
    zh8 = [results["zero_hint"]["8192"][m]["pct"] for m in modes]
    zh16 = [results["zero_hint"]["16384"][m]["pct"] for m in modes]
    axes[0].bar(x - w / 2, zh8, width=w, color="#3b82f6", label="L=8K (6 tests)")
    axes[0].bar(x + w / 2, zh16, width=w, color="#10b981", label="L=16K (6 tests)")
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylim(0, 112); axes[0].set_ylabel("Exact Retrieval (%)")
    axes[0].set_title("Zero-Hint Long-Span (300-tok Func & Spec)")
    axes[0].grid(axis="y", alpha=0.25); axes[0].legend(fontsize=8)

    # Panel 2: Standard NIAH Mean across 4K/8K/16K (15 tests)
    niah_mean = [np.mean([results["niah"][str(L)][m]["pct"] for L in (4096, 8192, 16384)]) for m in modes]
    bars = axes[1].bar(x, niah_mean, color=colors)
    for b, v in zip(bars, niah_mean):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}%", ha="center", fontsize=8.5, fontweight="bold")
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_ylim(0, 112); axes[1].set_ylabel("Mean NIAH Accuracy (4K-16K, %)")
    axes[1].set_title("Standard Multi-Depth NIAH (15 Tests)")
    axes[1].grid(axis="y", alpha=0.25)

    # Panel 3: Live PPL @ 4096 vs Active KV
    ppls = [results["ppl_4096"][m]["ppl"] for m in modes]
    kvs = [results["ppl_4096"][m]["avg_kv"] for m in modes]
    bars3 = axes[2].bar(x, ppls, color=colors)
    for b, v, kv in zip(bars3, ppls, kvs):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}\n({int(kv)} KV)", ha="center", fontsize=7.5)
    axes[2].set_xticks(x); axes[2].set_xticklabels(labels, fontsize=8)
    axes[2].set_ylim(min(ppls) * 0.9, max(ppls) * 1.15)
    axes[2].set_ylabel("Live Perplexity @ L=4096 (lower better)")
    axes[2].set_title("Long-Context Code PPL & Active KV")
    axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle(f"Tier 1.2: Pre-RoPE Clustering + Coherence Wavefront + Adaptive K_dyn ({MODEL_ID}, Zero Training)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig("exp5b_prerope_wavefront.png", bbox_inches="tight")
    print("DONE TIER 1.2 EXP5B PREROPE WAVEFRONT")


if __name__ == "__main__":
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'cpu'})")
    run()
