"""Parameter-matched Euclidean Post-RMSNorm looped graft control for Qwen3-0.6B.

Matches DAlembertSpinorLoopGraft (tiny_tool_router/train_student_arms.py) in:
  - Parameter count (~557K, within 0.05%)
  - Mid-layer placement (layer 13), width (D_s=144 = 48x3), ticks (K=6), hidden_mlp=256
  - Zero-init out_proj -> bit-identical to base model at step 0
  - Same D'Alembert velocity telemetry ||s_K - s_{K-1}|| and adaptive halting threshold
Replaces ONLY Cayley-Mobius S^2 precession/damping + DM chiral cross-product with plain
Euclidean dot-product slot attention + Post-RMSNorm residual updates.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class EuclideanPostRMSNormLoopGraft(nn.Module):
    def __init__(self, d_model: int = 1024, n_heads: int = 48, n_ticks: int = 6, hidden_mlp: int = 256):
        super().__init__()
        self.d_model = d_model
        self.H = n_heads
        self.D_s = n_heads * 3
        self.n_ticks = n_ticks

        self.in_norm = nn.RMSNorm(d_model)
        self.to_s0 = nn.Linear(d_model, self.D_s, bias=False)
        self.to_cond = nn.Linear(d_model, self.D_s, bias=False)

        # Plain Euclidean slot attention (no DM vector, no cross product, no S^2 constraint)
        self.slot_bias = nn.Parameter(torch.zeros(n_heads, n_heads))
        self.attn_scale = nn.Parameter(torch.tensor(1.5))
        self.g_attn = nn.Parameter(torch.full((n_heads,), 0.4))
        self.norm_attn = nn.RMSNorm(self.D_s)

        # Identical conditioned reaction MLP + Post-RMSNorm residual
        self.rx_in = nn.Linear(self.D_s * 2, hidden_mlp)
        self.rx_out = nn.Linear(hidden_mlp, self.D_s)
        self.g_mlp = nn.Parameter(torch.full((n_heads,), 0.4))
        self.norm_mlp = nn.RMSNorm(self.D_s)
        self.norm_s0 = nn.RMSNorm(self.D_s)

        # Zero-init output projection -> exact identity at step 0
        self.out_proj = nn.Linear(self.D_s, d_model, bias=False)
        nn.init.zeros_(self.out_proj.weight)

        self.last_eq_vel = None
        self.halt_eps = None
        self.last_halt_steps = []

    def _one_tick(self, s: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # s: [N, H, 3] float32, cond: [N, D_s] float32
        N, H, _ = s.shape
        # 1. Plain Euclidean dot-product attention across H slots + Post-RMSNorm
        logits = self.attn_scale.float() * torch.bmm(s, s.transpose(1, 2)) + self.slot_bias.float().unsqueeze(0)
        attn_w = F.softmax(logits, dim=-1)
        upd_a = torch.bmm(attn_w, s)
        ga = torch.sigmoid(self.g_attn.float()).view(1, H, 1)
        s_mid = self.norm_attn((s + ga * upd_a).reshape(N, self.D_s)).view(N, H, 3)

        # 2. Conditioned reaction MLP + Post-RMSNorm
        rx_inp = torch.cat([s_mid.reshape(N, self.D_s), cond], dim=-1)
        upd_m = self.rx_out(F.silu(self.rx_in(rx_inp.to(self.rx_in.weight.dtype)))).float().view(N, H, 3)
        gm = torch.sigmoid(self.g_mlp.float()).view(1, H, 1)
        s_next = self.norm_mlp((s_mid + gm * upd_m).reshape(N, self.D_s)).view(N, H, 3)
        return s_next

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, T, D = h.shape
        h_n = self.in_norm(h.to(self.to_s0.weight.dtype))
        s0 = self.norm_s0(self.to_s0(h_n).float()).view(B * T, self.H, 3)
        cond = self.to_cond(h_n).float().view(B * T, self.D_s)

        s = s0
        if self.halt_eps is None or self.training:
            prev_s = s
            for _ in range(self.n_ticks):
                prev_s = s
                s = self._one_tick(s, cond)
            vel = (s - prev_s).pow(2).sum(dim=-1).sqrt().mean(dim=-1).view(B, T)
            self.last_eq_vel = vel
        else:
            active = torch.ones(B * T, dtype=torch.bool, device=h.device)
            steps_taken = torch.zeros(B * T, dtype=torch.float32, device=h.device)
            for k in range(1, self.n_ticks + 1):
                if not active.any():
                    break
                s_new = self._one_tick(s, cond)
                step_v = (s_new - s).pow(2).sum(dim=-1).sqrt().mean(dim=-1)
                s = torch.where(active.view(-1, 1, 1), s_new, s)
                steps_taken = torch.where(active, torch.full_like(steps_taken, float(k)), steps_taken)
                active = active & (step_v >= self.halt_eps)
            self.last_halt_steps.append(steps_taken.view(B, T)[:, -1].detach().cpu().tolist())
            self.last_eq_vel = None

        delta = (s - s0).reshape(B, T, self.D_s).to(self.out_proj.weight.dtype)
        return h + self.out_proj(delta).to(h.dtype)
