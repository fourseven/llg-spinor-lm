"""Zero-shock One-Way Active depth+width expansion for Euclidean Llama + Learned Decay (R13).

Expands a compact 3-layer (ff=444) Llama+Decay model into a 6-layer (ff=888) model
with EXACT parameter parity to R11's DECAY model (28,980,516 trainable params):
  - Existing 3 blocks grow FFN width 444 -> 888 via SplitSwiGLU (old branch keeps exact weights
    AND AdamW state; new branch has full O(1) incoming w12 and zeroed outgoing w3).
  - 3 new interleaved blocks have full O(1) incoming qkv/w12 and zeroed outgoing proj & w3.
  - Result: |Delta L_0| == 0.0 (exact function preservation) with full step-1 gradients
    and exact separation of `old_params` vs `new_params` for Differential-LR Birth schedules!
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments import r8_controlled_ablation as r8


class SplitSwiGLU(nn.Module):
    """Exact additive decomposition of SwiGLU(d, f_old + f_add) preserving old AdamW state."""

    def __init__(self, old_mlp: r8.SwiGLU, d_model: int, f_add: int):
        super().__init__()
        self.old_mlp = old_mlp
        self.new_mlp = r8.SwiGLU(d_model, f_add)
        # One-Way Active: incoming w12 stays full O(1) init; outgoing w3 zeroed -> exact zero shock!
        nn.init.zeros_(self.new_mlp.w3.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.old_mlp(x) + self.new_mlp(x)


class GrowableLlamaDecay(nn.Module):
    """Exact R11 DECAY architecture (D=384, H=6, vocab=50257) supporting zero-shock 3L->6L + 444->888 growth."""

    def __init__(self, n_layers: int = 6, ff: int = 888, d: int = 384, n_heads: int = 6, vocab: int = 50257):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.vocab = vocab
        self.tok_emb = nn.Embedding(vocab, d)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        self.blocks = nn.ModuleList(
            [r8.LlamaBlock(d, n_heads, ff, use_decay=True) for _ in range(n_layers)]
        )
        self.norm_f = r8.RMSNorm(d)
        cos, sin = r8.precompute_rope_2d(2048, d // (2 * n_heads))
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self.expanded = False

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x, self.cos, self.sin)
        return self.lm_head(self.norm_f(x))

    def expand_one_way_active(self, target_layers: int = 6, target_ff: int = 888) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """In-place zero-shock One-Way Active expansion: 3L x 444 -> 6L x 888.

        Returns (old_params, new_params) with exact disjoint partition of all model.parameters().
        """
        assert not self.expanded, "Already expanded"
        old_n = len(self.blocks)
        assert target_layers == 2 * old_n, "Expected 2x depth expansion"
        device = self.tok_emb.weight.device
        dtype = self.tok_emb.weight.dtype

        # Collect existing parameter IDs before adding new modules
        old_param_ids = {id(p) for p in self.parameters()}
        new_blocks = []
        for blk in self.blocks:
            f_old = blk.mlp.w3.weight.shape[1]
            f_add = target_ff - f_old
            assert f_add > 0
            # Upgrade existing block's MLP to SplitSwiGLU (zero-shock on old branch!)
            blk.mlp = SplitSwiGLU(blk.mlp, self.d, f_add).to(device=device, dtype=dtype)
            new_blocks.append(blk)

            # Create interleaved new block with One-Way Active init (full O(1) incoming, zero outgoing)
            nb = r8.LlamaBlock(self.d, self.n_heads, target_ff, use_decay=True).to(device=device, dtype=dtype)
            nn.init.zeros_(nb.proj.weight)
            nn.init.zeros_(nb.mlp.w3.weight)
            new_blocks.append(nb)

        self.blocks = nn.ModuleList(new_blocks)
        self.expanded = True

        old_params, new_params = [], []
        for p in self.parameters():
            if id(p) in old_param_ids:
                old_params.append(p)
            else:
                new_params.append(p)
        return old_params, new_params
