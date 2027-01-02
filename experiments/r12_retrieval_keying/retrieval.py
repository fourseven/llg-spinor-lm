"""Partition-consistent external retrieval keyers and baselines for R12.

Compares:
  1. BM25 / exact lexical lookup (non-neural skeptical baseline)
  2. Bare token embedding (h_0), mid-layer (h_mid), and final-layer (h_L) cosine keys
  3. Tiny (3D + 2)-param Salience + Channel-Gated W_mem adapter over [h_0 ; h_L]
     (InfoNCE + cosine alignment, testing both unscaled and width-scaled wd_q).
"""

import math
import re
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "by", "for",
    "with", "from", "into", "onto", "over", "under", "near", "across", "along",
    "through", "during", "before", "after", "inside", "within", "upon", "about",
    "out", "off", "as", "is", "are", "was", "were", "be", "been", "did", "do",
    "does", "what", "which", "who", "why", "how", "when", "where", "its", "her",
    "his", "their", "that", "this", "these", "those",
})


def tokenize_words(text: str, drop_stop: bool = True) -> list[str]:
    words = TOKEN_RE.findall(text.lower())
    if drop_stop:
        return [w for w in words if w not in STOPWORDS]
    return words


class BM25Index:
    """Standard Okapi BM25 index over text clauses with optional recency tie-break."""

    def __init__(self, clauses: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs = [tokenize_words(c) for c in clauses]
        self.n_docs = len(self.docs)
        self.doc_lens = np.array([len(d) for d in self.docs], dtype=np.float64)
        self.avgdl = float(self.doc_lens.mean()) if self.n_docs > 0 else 1.0
        self.tfs = [Counter(d) for d in self.docs]
        df = Counter()
        for tf in self.tfs:
            for term in tf:
                df[term] += 1
        self.idf = {
            term: math.log((self.n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def memory_bytes(self) -> int:
        # Approximate inverted/doc-tf footprint in bytes
        total = sum(len(tf) * 16 for tf in self.tfs) + len(self.idf) * 24
        return int(total)

    def score_all(self, query: str, recency_eps: float = 0.0) -> np.ndarray:
        q_terms = tokenize_words(query)
        scores = np.zeros(self.n_docs, dtype=np.float64)
        for term in q_terms:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for idx, tf in enumerate(self.tfs):
                f = tf.get(term, 0)
                if f == 0:
                    continue
                denom = f + self.k1 * (1.0 - self.b + self.b * self.doc_lens[idx] / max(self.avgdl, 1e-6))
                scores[idx] += idf * (f * (self.k1 + 1.0)) / denom
        if recency_eps > 0.0 and self.n_docs > 1:
            # Tiny monotone recency preference (breaks ties / favors latest overwrite)
            pos_frac = np.linspace(0.0, 1.0, self.n_docs, dtype=np.float64)
            scores = scores + recency_eps * pos_frac
        return scores


def exact_lexical_binding_predict(x: torch.Tensor, v0: int = 64) -> torch.Tensor:
    """Skeptical non-neural baseline for R11 synthetic binding/overwrite tasks.

    Scans 4-token records `[1, 2, key, val]` left-to-right and returns the LAST
    value bound to the final query token `x[:, -1]` (0 if absent).
    """
    n, length = x.shape
    r = length // 4 - 1
    recs = x[:, :-4].view(n, r, 4)
    keys = recs[:, :, 2]   # [n, r]
    vals = recs[:, :, 3]   # [n, r]
    query = x[:, -1:]      # [n, 1]
    matches = keys == query  # [n, r]
    # Find last matching index via argmax on masked positions
    pos = torch.arange(r, device=x.device).unsqueeze(0).expand_as(matches)
    last_pos = torch.where(matches, pos, torch.full_like(pos, -1)).argmax(dim=1)
    has_match = matches.any(dim=1)
    gathered = vals[torch.arange(n, device=x.device), last_pos]
    return torch.where(has_match, gathered, torch.full_like(gathered, v0))


def gibbs_retrieve(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    tau: float = 0.06,
    recency_bias: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Partition-consistent Gibbs/softmax retrieval over candidate keys.

    query: [B, K_dim] (unit-normalized)
    keys:  [B, M, K_dim] (unit-normalized)
    values: [B, M, V_dim]
    Returns (weighted_value [B, V_dim], attn_weights [B, M]) with sum(attn_weights, -1) == 1.
    """
    sim = torch.bmm(keys, query.unsqueeze(-1)).squeeze(-1) / tau  # [B, M]
    if recency_bias != 0.0 and keys.size(1) > 1:
        m = keys.size(1)
        pos = torch.linspace(0.0, 1.0, m, device=keys.device, dtype=sim.dtype)
        sim = sim + recency_bias * pos.unsqueeze(0)
    weights = F.softmax(sim, dim=-1)
    out = torch.bmm(weights.unsqueeze(1), values).squeeze(1)
    return out, weights


class SalienceWMemAdapter(nn.Module):
    """Tiny (3D + 2)-parameter Salience + Channel-Gated W_mem retrieval keyer.

    Given per-token centered bare embeddings u_i = h0_i - mu0 and detrended late
    states v_i = hL_i - muL within a clause, computes:
      alpha_i = softmax(q_sal . u_i)
      p0 = normalize(sum_i alpha_i u_i),  pL = normalize(sum_i alpha_i v_i)
      x  = [p0 ; pL] in R^{2D}
      g  = exp([beta_0 + theta_0 ; beta_L + theta_L]) in R^{2D}
      k  = normalize(W_0 (g * x)) in S^{k_dim - 1}
    where W_0 is a fixed orthonormal projection (0 trainable params).
    Total trainable params = D (q_sal) + 2D (theta) + 2 (beta_0, beta_L) = 3D + 2.
    """

    def __init__(self, d_model: int, k_dim: int = 256, seed: int = 42):
        super().__init__()
        self.d_model = d_model
        self.k_dim = k_dim
        self.q_sal = nn.Parameter(torch.zeros(d_model))
        self.theta = nn.Parameter(torch.zeros(2 * d_model))
        self.beta = nn.Parameter(torch.zeros(2))  # [beta_h0, beta_hL]

        # Fixed orthonormal random projection W_0 in R^{k_dim x 2D}
        gen = torch.Generator().manual_seed(seed)
        raw = torch.randn(k_dim, 2 * d_model, generator=gen)
        q_mat, _ = torch.linalg.qr(raw.T, mode="reduced")  # [2D, k_dim]
        self.register_buffer("w0", q_mat.T.contiguous())    # [k_dim, 2D]

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def group_gains(self) -> tuple[float, float, float]:
        """Return mean effective gate on h0, mean effective gate on hL, and ratio g_h0 / g_hL."""
        with torch.no_grad():
            g0 = torch.exp(self.beta[0] + self.theta[: self.d_model]).mean().item()
            gL = torch.exp(self.beta[1] + self.theta[self.d_model :]).mean().item()
        return g0, gL, g0 / max(gL, 1e-8)

    def encode_clause(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Encode one clause: u, v are [L, D] centered h0 and detrended hL."""
        sal_logits = u @ self.q_sal  # [L]
        alpha = F.softmax(sal_logits, dim=0).unsqueeze(-1)  # [L, 1]
        p0 = F.normalize((alpha * u).sum(dim=0), dim=-1)
        pL = F.normalize((alpha * v).sum(dim=0), dim=-1)
        x = torch.cat([p0, pL], dim=-1)  # [2D]
        g0 = torch.exp((self.beta[0] + self.theta[: self.d_model]).clamp(-6.0, 6.0))
        gL = torch.exp((self.beta[1] + self.theta[self.d_model :]).clamp(-6.0, 6.0))
        gx = x * torch.cat([g0, gL], dim=-1)
        return F.normalize(self.w0 @ gx, dim=-1)

    def encode_batch(
        self, u_list: list[torch.Tensor], v_list: list[torch.Tensor]
    ) -> torch.Tensor:
        return torch.stack([self.encode_clause(u, v) for u, v in zip(u_list, v_list)], dim=0)


def infonce_align_loss(
    q_keys: torch.Tensor,
    pos_keys: torch.Tensor,
    tau: float = 0.06,
    lambda_align: float = 2.5,
) -> torch.Tensor:
    """In-batch InfoNCE + Wang-Isola alignment loss on unit-normalized keys."""
    logits = (q_keys @ pos_keys.T) / tau
    labels = torch.arange(q_keys.size(0), device=q_keys.device)
    nce = F.cross_entropy(logits, labels)
    align = (1.0 - (q_keys * pos_keys).sum(dim=-1)).mean()
    return nce + lambda_align * align
