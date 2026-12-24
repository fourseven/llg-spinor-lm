"""Fused Triton Kernels for Complex SU(2) Spinor Language Models.

Provides autograd-compatible GPU kernels (tested on Turing sm_75, CUDA):
  1. `triton_su2_quartic_attn(q, k, v, rates, powers)`:
     Tiled causal power-law spinor attention with learned exponential distance
     decay:
         sim_ij = clamp(0.5 * (1 + q_i . k_j), 1e-5)
         s_ij   = sim_ij^{powers[h]} * exp(-rates[h] * (i - j))  for j <= i
         O_i    = sum_j (s_ij / (sum_m s_im + 1e-6)) * V_j
     Uses online row-max shifting in log2 space so FP16 Tensor Core dots never
     underflow even at high powers (e.g. sim=0.1, p=8 -> s=1e-8), O(T) HBM
     memory, IEEE precision for FP32 dots, and separate dKV/dQ backward passes
     (zero atomics on dQ/dK/dV; atomic reductions on per-head drates/dpowers).

  2. `triton_su2_spinor_step(q, H, omega, omega0, gamma, dt=0.5, noise_std=0.0)`:
     Single-pass register-fused unit-quaternion left rotation + U(1) common
     phase rotation + S^3 normalized tangent retraction, plus a recomputing
     single-pass fused backward pass (zero saved intermediate tensors).

  3. `fast_episodic_copy_add(logits, idx, probs_j, g_copy)`:
     Sparse duplicate-aggregating scatter-add for Episodic Copy Radar that avoids
     allocating a dense (B, T, vocab_size) FP32 copy distribution buffer
     (O(B*T^2) auxiliary memory, O(B*T^3) matrix-multiply compute).

Includes pure-PyTorch reference implementations for testing and CPU fallback.
"""
import math
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


# ============================================================================
# Pure-PyTorch Reference Implementations (for exactness tests & CPU fallback)
# ============================================================================
def ref_quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dim=-1)


def ref_su2_spinor_step(
    q: torch.Tensor,
    H: torch.Tensor,
    omega: torch.Tensor,
    omega0: torch.Tensor,
    gamma: torch.Tensor,
    dt: float = 0.5,
    noise_std: float = 0.0,
) -> torch.Tensor:
    orig = q.dtype
    q = q.float()
    H = H.float()
    if noise_std > 0.0:
        H = H + (noise_std / math.sqrt(dt)) * torch.randn_like(H)

    u = 0.5 * dt * omega.float() * H[..., 1:]
    u_norm = torch.sqrt(1.0 + (u * u).sum(dim=-1, keepdim=True))
    R = torch.cat([torch.ones_like(u_norm), u], dim=-1) / u_norm
    q = ref_quat_mul(R, q)

    phi = 0.5 * dt * omega0.float() * H[..., 0:1]
    cp, sp = torch.cos(phi).squeeze(-1), torch.sin(phi).squeeze(-1)
    q0, q1, q2, q3 = q.unbind(-1)
    q = torch.stack([
        q0 * cp - q3 * sp,
        q1 * cp + q2 * sp,
        q2 * cp - q1 * sp,
        q3 * cp + q0 * sp,
    ], dim=-1)

    dot = (q * H).sum(dim=-1, keepdim=True)
    H_tan = H - dot * q
    q_next = F.normalize(q + dt * gamma.float() * H_tan, dim=-1, eps=1e-6)
    return q_next.to(orig)


def ref_su2_quartic_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rates: torch.Tensor,
    powers: torch.Tensor,
) -> torch.Tensor:
    B, H, T, D = q.shape
    pos = torch.arange(T, device=q.device, dtype=torch.float32)
    dist = (pos[:, None] - pos[None, :]).clamp(min=0)
    causal = torch.tril(torch.ones(T, T, device=q.device, dtype=torch.float32))
    decay = torch.exp(-rates.float().view(1, H, 1, 1) * dist.view(1, 1, T, T)) * causal.view(1, 1, T, T)
    sim = (0.5 * (1.0 + torch.matmul(q.float(), k.float().transpose(-2, -1)))).clamp(min=1e-5)
    scores = (sim ** powers.float().view(1, H, 1, 1)) * decay
    w = (scores / (scores.sum(dim=-1, keepdim=True) + 1e-6)).to(v.dtype)
    return torch.matmul(w, v)


def fast_episodic_copy_add(
    logits: torch.Tensor,
    idx: torch.Tensor,
    probs_j: torch.Tensor,
    g_copy: torch.Tensor,
) -> torch.Tensor:
    """Duplicate-aggregating scatter-add for Episodic Copy Radar.

    Avoids allocating a dense (B, T, vocab_size) FP32 copy distribution buffer
    by aggregating duplicate candidate tokens over the (T-1) prior positions
    (O(B*T^2) auxiliary memory, O(B*T^3) bmm compute). Note `logits.scatter_add`
    still returns a new logits tensor.
    """
    B, T = idx.shape
    if T <= 1:
        return logits
    cand = idx[:, 1:]  # (B, T-1)
    # Match matrix among candidate tokens: eq[b, j, k] = (cand[b, j] == cand[b, k])
    eq = cand.unsqueeze(2) == cand.unsqueeze(1)
    # Keep only the first occurrence k of each unique candidate token in cand[b]
    strict_lower = torch.tril(torch.ones(T - 1, T - 1, device=idx.device, dtype=torch.bool), diagonal=-1)
    has_earlier = (eq & strict_lower.unsqueeze(0)).any(dim=2)  # (B, T-1): True iff some m < k has cand[m] == cand[k]
    is_first = ~has_earlier  # (B, T-1)
    # Routing matrix M[b, j, k] = 1 iff cand[b, j] == cand[b, k] and k is the first occurrence
    M = (eq & is_first.unsqueeze(1)).float()  # (B, T-1, T-1)
    with torch.amp.autocast(device_type=logits.device.type, enabled=False):
        agg_probs = torch.bmm(probs_j.float(), M)  # (B, T, T-1) strictly FP32 even inside AMP
        boost = (g_copy.float() * torch.log1p(20.0 * agg_probs)).to(logits.dtype)
    return logits.scatter_add(2, cand.unsqueeze(1).expand(B, T, T - 1), boost)


# ============================================================================
# Triton Kernels
# ============================================================================
if HAS_TRITON:
    # ------------------------------------------------------------------------
    # Kernel 1: Underflow-Safe Tiled Causal Power-Law Spinor Attention
    # Online log2 row-max shifting prevents FP16 underflow even at sim=0.1, p=8.
    # ------------------------------------------------------------------------
    @triton.jit
    def _su2_qattn_fwd_kernel(
        Q_ptr, K_ptr, V_ptr, Rates_ptr, Powers_ptr, Out_ptr, Log2L_ptr,
        stride_qb, stride_qh, stride_qm, stride_qd,
        stride_kb, stride_kh, stride_kn, stride_kd,
        stride_vb, stride_vh, stride_vn, stride_vd,
        stride_ob, stride_oh, stride_om, stride_od,
        stride_lb, stride_lh, stride_lm,
        H, T, D,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        IS_FP32: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < T
        mask_d = offs_d < D

        rate_log2 = tl.load(Rates_ptr + h).to(tl.float32) * 1.4426950408889634
        power = tl.load(Powers_ptr + h).to(tl.float32)

        q_ptrs = Q_ptr + b * stride_qb + h * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
        q = tl.load(q_ptrs, mask=mask_m[:, None] & mask_d[None, :], other=0.0)

        acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        m_i = tl.full((BLOCK_M,), -1.0e9, dtype=tl.float32)

        max_n = tl.minimum((pid_m + 1) * BLOCK_M, T)
        k_base = K_ptr + b * stride_kb + h * stride_kh
        v_base = V_ptr + b * stride_vb + h * stride_vh

        for start_n in range(0, max_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < T

            k_t = tl.load(
                k_base + offs_n[None, :] * stride_kn + offs_d[:, None] * stride_kd,
                mask=mask_d[:, None] & mask_n[None, :],
                other=0.0,
            )
            v = tl.load(
                v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
                mask=mask_n[:, None] & mask_d[None, :],
                other=0.0,
            )

            if IS_FP32:
                qk = tl.dot(q, k_t, input_precision="ieee", out_dtype=tl.float32)
            else:
                qk = tl.dot(q, k_t, out_dtype=tl.float32)
            sim = tl.maximum(0.5 * (1.0 + qk), 1e-5)

            dist = (offs_m[:, None] - offs_n[None, :]).to(tl.float32)
            causal = (offs_m[:, None] >= offs_n[None, :]) & mask_m[:, None] & mask_n[None, :]
            log2_s = tl.where(causal, power * tl.math.log2(sim) - rate_log2 * tl.maximum(dist, 0.0), -1.0e9)

            m_ij = tl.max(log2_s, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.math.exp2(m_i - m_new)
            s_scaled = tl.where(causal, tl.math.exp2(log2_s - m_new[:, None]), 0.0)

            l_i = l_i * alpha + tl.sum(s_scaled, axis=1)
            acc = acc * alpha[:, None]
            if IS_FP32:
                acc += tl.dot(s_scaled, v, input_precision="ieee", out_dtype=tl.float32)
            else:
                acc += tl.dot(s_scaled.to(v.dtype), v, out_dtype=tl.float32)
            m_i = m_new

        # Exact unshifted denominator L_i = 2^{m_i} * l_i + 1e-6:
        #   out = (2^{m_i} * acc) / (2^{m_i} * l_i + 1e-6) = acc / (l_i + 1e-6 * 2^{-m_i})
        eps_scaled = 1e-6 * tl.math.exp2(-m_i)
        denom_scaled = l_i + eps_scaled
        out = acc / denom_scaled[:, None]
        log2_L = m_i + tl.math.log2(denom_scaled)

        o_ptrs = Out_ptr + b * stride_ob + h * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
        tl.store(o_ptrs, out.to(Out_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_d[None, :])

        l_ptrs = Log2L_ptr + b * stride_lb + h * stride_lh + offs_m * stride_lm
        tl.store(l_ptrs, log2_L, mask=mask_m)


    @triton.jit
    def _su2_qattn_bwd_preprocess(
        Out_ptr, dO_ptr, Delta_ptr,
        stride_ob, stride_oh, stride_om, stride_od,
        stride_dob, stride_doh, stride_dom, stride_dod,
        stride_db, stride_dh, stride_dm,
        H, T, D,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < T
        mask_d = offs_d < D

        o = tl.load(
            Out_ptr + b * stride_ob + h * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od,
            mask=mask_m[:, None] & mask_d[None, :], other=0.0
        ).to(tl.float32)
        do = tl.load(
            dO_ptr + b * stride_dob + h * stride_doh + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod,
            mask=mask_m[:, None] & mask_d[None, :], other=0.0
        ).to(tl.float32)
        delta = tl.sum(o * do, axis=1)
        tl.store(Delta_ptr + b * stride_db + h * stride_dh + offs_m * stride_dm, delta, mask=mask_m)


    @triton.jit
    def _su2_qattn_bwd_dkv_kernel(
        Q_ptr, K_ptr, V_ptr, dO_ptr, Log2L_ptr, Delta_ptr,
        Rates_ptr, Powers_ptr,
        dK_ptr, dV_ptr, dRates_ptr, dPowers_ptr,
        stride_qb, stride_qh, stride_qm, stride_qd,
        stride_kb, stride_kh, stride_kn, stride_kd,
        stride_vb, stride_vh, stride_vn, stride_vd,
        stride_dob, stride_doh, stride_dom, stride_dod,
        stride_lb, stride_lh, stride_lm,
        H, T, D,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        IS_FP32: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, BLOCK_D)
        mask_n = offs_n < T
        mask_d = offs_d < D

        rate_log2 = tl.load(Rates_ptr + h).to(tl.float32) * 1.4426950408889634
        power = tl.load(Powers_ptr + h).to(tl.float32)

        k_t = tl.load(
            K_ptr + b * stride_kb + h * stride_kh + offs_n[None, :] * stride_kn + offs_d[:, None] * stride_kd,
            mask=mask_d[:, None] & mask_n[None, :], other=0.0
        )
        v_t = tl.load(
            V_ptr + b * stride_vb + h * stride_vh + offs_n[None, :] * stride_vn + offs_d[:, None] * stride_vd,
            mask=mask_d[:, None] & mask_n[None, :], other=0.0
        )

        dk = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        dv = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        drate_acc = 0.0
        dpow_acc = 0.0

        q_base = Q_ptr + b * stride_qb + h * stride_qh
        do_base = dO_ptr + b * stride_dob + h * stride_doh
        l_base = Log2L_ptr + b * stride_lb + h * stride_lh
        del_base = Delta_ptr + b * stride_lb + h * stride_lh

        start_m_begin = (pid_n * BLOCK_N // BLOCK_M) * BLOCK_M
        for start_m in range(start_m_begin, T, BLOCK_M):
            offs_m = start_m + tl.arange(0, BLOCK_M)
            mask_m = offs_m < T

            q = tl.load(
                q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
                mask=mask_m[:, None] & mask_d[None, :], other=0.0
            )
            do = tl.load(
                do_base + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod,
                mask=mask_m[:, None] & mask_d[None, :], other=0.0
            )
            log2_l_m = tl.load(l_base + offs_m * stride_lm, mask=mask_m, other=0.0)
            del_m = tl.load(del_base + offs_m * stride_lm, mask=mask_m, other=0.0)

            if IS_FP32:
                qk = tl.dot(q, k_t, input_precision="ieee", out_dtype=tl.float32)
            else:
                qk = tl.dot(q, k_t, out_dtype=tl.float32)
            raw_sim = 0.5 * (1.0 + qk)
            sim = tl.maximum(raw_sim, 1e-5)
            log2_sim = tl.math.log2(sim)
            dist = tl.maximum((offs_m[:, None] - offs_n[None, :]).to(tl.float32), 0.0)
            causal = (offs_m[:, None] >= offs_n[None, :]) & mask_m[:, None] & mask_n[None, :]

            # Compute normalized weight w = s / L directly in log2 space (underflow-safe!)
            log2_w = power * log2_sim - rate_log2 * dist - log2_l_m[:, None]
            w = tl.where(causal, tl.math.exp2(log2_w), 0.0)

            if IS_FP32:
                dv += tl.dot(tl.trans(w), do, input_precision="ieee", out_dtype=tl.float32)
                dov = tl.dot(do, v_t, input_precision="ieee", out_dtype=tl.float32)
            else:
                dv += tl.dot(tl.trans(w.to(do.dtype)), do, out_dtype=tl.float32)
                dov = tl.dot(do, v_t, out_dtype=tl.float32)

            d_eta = w * (dov - del_m[:, None])

            dpow_acc += tl.sum(d_eta * log2_sim)
            drate_acc -= tl.sum(d_eta * dist)

            dqk = tl.where(raw_sim > 1e-5, (0.5 * power) * d_eta / sim, 0.0)
            if IS_FP32:
                dk += tl.dot(tl.trans(dqk), q, input_precision="ieee", out_dtype=tl.float32)
            else:
                dk += tl.dot(tl.trans(dqk.to(q.dtype)), q, out_dtype=tl.float32)

        tl.store(
            dK_ptr + b * stride_kb + h * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
            dk.to(dK_ptr.dtype.element_ty), mask=mask_n[:, None] & mask_d[None, :]
        )
        tl.store(
            dV_ptr + b * stride_vb + h * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
            dv.to(dV_ptr.dtype.element_ty), mask=mask_n[:, None] & mask_d[None, :]
        )
        tl.atomic_add(dRates_ptr + h, drate_acc)
        tl.atomic_add(dPowers_ptr + h, dpow_acc * 0.6931471805599453)


    @triton.jit
    def _su2_qattn_bwd_dq_kernel(
        Q_ptr, K_ptr, V_ptr, dO_ptr, Log2L_ptr, Delta_ptr,
        Rates_ptr, Powers_ptr, dQ_ptr,
        stride_qb, stride_qh, stride_qm, stride_qd,
        stride_kb, stride_kh, stride_kn, stride_kd,
        stride_vb, stride_vh, stride_vn, stride_vd,
        stride_dob, stride_doh, stride_dom, stride_dod,
        stride_lb, stride_lh, stride_lm,
        H, T, D,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
        IS_FP32: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < T
        mask_d = offs_d < D

        rate_log2 = tl.load(Rates_ptr + h).to(tl.float32) * 1.4426950408889634
        power = tl.load(Powers_ptr + h).to(tl.float32)

        q = tl.load(
            Q_ptr + b * stride_qb + h * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
            mask=mask_m[:, None] & mask_d[None, :], other=0.0
        )
        do = tl.load(
            dO_ptr + b * stride_dob + h * stride_doh + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod,
            mask=mask_m[:, None] & mask_d[None, :], other=0.0
        )
        log2_l_m = tl.load(Log2L_ptr + b * stride_lb + h * stride_lh + offs_m * stride_lm, mask=mask_m, other=0.0)
        del_m = tl.load(Delta_ptr + b * stride_lb + h * stride_lh + offs_m * stride_lm, mask=mask_m, other=0.0)

        dq = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        max_n = tl.minimum((pid_m + 1) * BLOCK_M, T)
        k_base = K_ptr + b * stride_kb + h * stride_kh
        v_base = V_ptr + b * stride_vb + h * stride_vh

        for start_n in range(0, max_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < T

            k = tl.load(
                k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
                mask=mask_n[:, None] & mask_d[None, :], other=0.0
            )
            v_t = tl.load(
                v_base + offs_n[None, :] * stride_vn + offs_d[:, None] * stride_vd,
                mask=mask_d[:, None] & mask_n[None, :], other=0.0
            )

            if IS_FP32:
                qk = tl.dot(q, tl.trans(k), input_precision="ieee", out_dtype=tl.float32)
                dov = tl.dot(do, v_t, input_precision="ieee", out_dtype=tl.float32)
            else:
                qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
                dov = tl.dot(do, v_t, out_dtype=tl.float32)

            raw_sim = 0.5 * (1.0 + qk)
            sim = tl.maximum(raw_sim, 1e-5)
            dist = tl.maximum((offs_m[:, None] - offs_n[None, :]).to(tl.float32), 0.0)
            causal = (offs_m[:, None] >= offs_n[None, :]) & mask_m[:, None] & mask_n[None, :]

            log2_w = power * tl.math.log2(sim) - rate_log2 * dist - log2_l_m[:, None]
            w = tl.where(causal, tl.math.exp2(log2_w), 0.0)
            dqk = tl.where(raw_sim > 1e-5, (0.5 * power) * w * (dov - del_m[:, None]) / sim, 0.0)

            if IS_FP32:
                dq += tl.dot(dqk, k, input_precision="ieee", out_dtype=tl.float32)
            else:
                dq += tl.dot(dqk.to(k.dtype), k, out_dtype=tl.float32)

        tl.store(
            dQ_ptr + b * stride_qb + h * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
            dq.to(dQ_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_d[None, :]
        )


    # ------------------------------------------------------------------------
    # Kernel 2: Register-Fused Complex SU(2) Spinor Evolution Step (Fwd + Bwd)
    # ------------------------------------------------------------------------
    @triton.jit
    def _su2_spinor_step_fwd_kernel(
        Q_ptr, H_ptr, Om_ptr, Om0_ptr, Gam_ptr, Out_ptr,
        N_bt, S, dt,
        BLOCK_BT: tl.constexpr,
    ):
        pid_bt = tl.program_id(0)
        s = tl.program_id(1)
        offs_bt = pid_bt * BLOCK_BT + tl.arange(0, BLOCK_BT)
        mask = offs_bt < N_bt

        om = tl.load(Om_ptr + s).to(tl.float32)
        om0 = tl.load(Om0_ptr + s).to(tl.float32)
        gam = tl.load(Gam_ptr + s).to(tl.float32)

        base = (offs_bt * S + s) * 4
        q0 = tl.load(Q_ptr + base + 0, mask=mask, other=1.0).to(tl.float32)
        q1 = tl.load(Q_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        q2 = tl.load(Q_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        q3 = tl.load(Q_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)

        h0 = tl.load(H_ptr + base + 0, mask=mask, other=0.0).to(tl.float32)
        h1 = tl.load(H_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        h2 = tl.load(H_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        h3 = tl.load(H_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)

        c_dt = 0.5 * dt
        # Stage 1: Normalized quaternion left rotation
        u1 = c_dt * om * h1
        u2 = c_dt * om * h2
        u3 = c_dt * om * h3
        inv_un = tl.rsqrt(1.0 + u1 * u1 + u2 * u2 + u3 * u3)
        r0 = inv_un
        r1 = u1 * inv_un
        r2 = u2 * inv_un
        r3 = u3 * inv_un

        a0 = r0 * q0 - r1 * q1 - r2 * q2 - r3 * q3
        a1 = r0 * q1 + r1 * q0 + r2 * q3 - r3 * q2
        a2 = r0 * q2 - r1 * q3 + r2 * q0 + r3 * q1
        a3 = r0 * q3 + r1 * q2 - r2 * q1 + r3 * q0

        # Stage 2: Common U(1) phase rotation
        phi = c_dt * om0 * h0
        cp = tl.cos(phi)
        sp = tl.sin(phi)
        b0 = a0 * cp - a3 * sp
        b1 = a1 * cp + a2 * sp
        b2 = a2 * cp - a1 * sp
        b3 = a3 * cp + a0 * sp

        # Stage 3: Normalized tangent retraction on S^3
        dot = b0 * h0 + b1 * h1 + b2 * h2 + b3 * h3
        gdt = dt * gam
        z0 = b0 + gdt * (h0 - dot * b0)
        z1 = b1 + gdt * (h1 - dot * b1)
        z2 = b2 + gdt * (h2 - dot * b2)
        z3 = b3 + gdt * (h3 - dot * b3)
        inv_zn = tl.rsqrt(tl.maximum(z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3, 1e-12))

        tl.store(Out_ptr + base + 0, (z0 * inv_zn).to(Out_ptr.dtype.element_ty), mask=mask)
        tl.store(Out_ptr + base + 1, (z1 * inv_zn).to(Out_ptr.dtype.element_ty), mask=mask)
        tl.store(Out_ptr + base + 2, (z2 * inv_zn).to(Out_ptr.dtype.element_ty), mask=mask)
        tl.store(Out_ptr + base + 3, (z3 * inv_zn).to(Out_ptr.dtype.element_ty), mask=mask)


    @triton.jit
    def _su2_spinor_step_bwd_kernel(
        Q_ptr, H_ptr, Om_ptr, Om0_ptr, Gam_ptr, dY_ptr,
        dQ_ptr, dH_ptr, dOm_ptr, dOm0_ptr, dGam_ptr,
        N_bt, S, dt,
        BLOCK_BT: tl.constexpr,
    ):
        pid_bt = tl.program_id(0)
        s = tl.program_id(1)
        offs_bt = pid_bt * BLOCK_BT + tl.arange(0, BLOCK_BT)
        mask = offs_bt < N_bt

        om = tl.load(Om_ptr + s).to(tl.float32)
        om0 = tl.load(Om0_ptr + s).to(tl.float32)
        gam = tl.load(Gam_ptr + s).to(tl.float32)

        base = (offs_bt * S + s) * 4
        q0 = tl.load(Q_ptr + base + 0, mask=mask, other=1.0).to(tl.float32)
        q1 = tl.load(Q_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        q2 = tl.load(Q_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        q3 = tl.load(Q_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)

        h0 = tl.load(H_ptr + base + 0, mask=mask, other=0.0).to(tl.float32)
        h1 = tl.load(H_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        h2 = tl.load(H_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        h3 = tl.load(H_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)

        dy0 = tl.load(dY_ptr + base + 0, mask=mask, other=0.0).to(tl.float32)
        dy1 = tl.load(dY_ptr + base + 1, mask=mask, other=0.0).to(tl.float32)
        dy2 = tl.load(dY_ptr + base + 2, mask=mask, other=0.0).to(tl.float32)
        dy3 = tl.load(dY_ptr + base + 3, mask=mask, other=0.0).to(tl.float32)

        c_dt = 0.5 * dt
        u1 = c_dt * om * h1
        u2 = c_dt * om * h2
        u3 = c_dt * om * h3
        inv_un = tl.rsqrt(1.0 + u1 * u1 + u2 * u2 + u3 * u3)
        r0 = inv_un
        r1 = u1 * inv_un
        r2 = u2 * inv_un
        r3 = u3 * inv_un

        a0 = r0 * q0 - r1 * q1 - r2 * q2 - r3 * q3
        a1 = r0 * q1 + r1 * q0 + r2 * q3 - r3 * q2
        a2 = r0 * q2 - r1 * q3 + r2 * q0 + r3 * q1
        a3 = r0 * q3 + r1 * q2 - r2 * q1 + r3 * q0

        phi = c_dt * om0 * h0
        cp = tl.cos(phi)
        sp = tl.sin(phi)
        b0 = a0 * cp - a3 * sp
        b1 = a1 * cp + a2 * sp
        b2 = a2 * cp - a1 * sp
        b3 = a3 * cp + a0 * sp

        dot = b0 * h0 + b1 * h1 + b2 * h2 + b3 * h3
        t0 = h0 - dot * b0
        t1 = h1 - dot * b1
        t2 = h2 - dot * b2
        t3 = h3 - dot * b3
        gdt = dt * gam
        z0 = b0 + gdt * t0
        z1 = b1 + gdt * t1
        z2 = b2 + gdt * t2
        z3 = b3 + gdt * t3
        zn2 = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3
        inv_zn = tl.rsqrt(tl.maximum(zn2, 1e-12))
        y0 = z0 * inv_zn
        y1 = z1 * inv_zn
        y2 = z2 * inv_zn
        y3 = z3 * inv_zn

        ydy = y0 * dy0 + y1 * dy1 + y2 * dy2 + y3 * dy3
        gt_eps = zn2 > 1e-12
        dz0 = tl.where(gt_eps, (dy0 - ydy * y0) * inv_zn, dy0 * 1e6)
        dz1 = tl.where(gt_eps, (dy1 - ydy * y1) * inv_zn, dy1 * 1e6)
        dz2 = tl.where(gt_eps, (dy2 - ydy * y2) * inv_zn, dy2 * 1e6)
        dz3 = tl.where(gt_eps, (dy3 - ydy * y3) * inv_zn, dy3 * 1e6)

        dgam_v = dt * (dz0 * t0 + dz1 * t1 + dz2 * t2 + dz3 * t3)
        dt0 = gdt * dz0
        dt1 = gdt * dz1
        dt2 = gdt * dz2
        dt3 = gdt * dz3

        d_dot = -(dt0 * b0 + dt1 * b1 + dt2 * b2 + dt3 * b3)
        dh0 = dt0 + d_dot * b0
        dh1 = dt1 + d_dot * b1
        dh2 = dt2 + d_dot * b2
        dh3 = dt3 + d_dot * b3

        db0 = dz0 - dot * dt0 + d_dot * h0
        db1 = dz1 - dot * dt1 + d_dot * h1
        db2 = dz2 - dot * dt2 + d_dot * h2
        db3 = dz3 - dot * dt3 + d_dot * h3

        da0 = db0 * cp + db3 * sp
        da1 = db1 * cp - db2 * sp
        da2 = db2 * cp + db1 * sp
        da3 = db3 * cp - db0 * sp

        dphi = -db0 * b3 + db1 * b2 - db2 * b1 + db3 * b0
        dh0 = dh0 + dphi * c_dt * om0
        dom0_v = dphi * c_dt * h0

        dq0 = da0 * r0 + da1 * r1 + da2 * r2 + da3 * r3
        dq1 = -da0 * r1 + da1 * r0 + da2 * r3 - da3 * r2
        dq2 = -da0 * r2 - da1 * r3 + da2 * r0 + da3 * r1
        dq3 = -da0 * r3 + da1 * r2 - da2 * r1 + da3 * r0

        dr0 = da0 * q0 + da1 * q1 + da2 * q2 + da3 * q3
        dr1 = -da0 * q1 + da1 * q0 - da2 * q3 + da3 * q2
        dr2 = -da0 * q2 + da1 * q3 + da2 * q0 - da3 * q1
        dr3 = -da0 * q3 - da1 * q2 + da2 * q1 + da3 * q0

        rdr = r0 * dr0 + r1 * dr1 + r2 * dr2 + r3 * dr3
        du1 = (dr1 - rdr * r1) * inv_un
        du2 = (dr2 - rdr * r2) * inv_un
        du3 = (dr3 - rdr * r3) * inv_un

        dh1 = dh1 + du1 * c_dt * om
        dh2 = dh2 + du2 * c_dt * om
        dh3 = dh3 + du3 * c_dt * om
        dom_v = c_dt * (du1 * h1 + du2 * h2 + du3 * h3)

        tl.store(dQ_ptr + base + 0, dq0.to(dQ_ptr.dtype.element_ty), mask=mask)
        tl.store(dQ_ptr + base + 1, dq1.to(dQ_ptr.dtype.element_ty), mask=mask)
        tl.store(dQ_ptr + base + 2, dq2.to(dQ_ptr.dtype.element_ty), mask=mask)
        tl.store(dQ_ptr + base + 3, dq3.to(dQ_ptr.dtype.element_ty), mask=mask)

        tl.store(dH_ptr + base + 0, dh0.to(dH_ptr.dtype.element_ty), mask=mask)
        tl.store(dH_ptr + base + 1, dh1.to(dH_ptr.dtype.element_ty), mask=mask)
        tl.store(dH_ptr + base + 2, dh2.to(dH_ptr.dtype.element_ty), mask=mask)
        tl.store(dH_ptr + base + 3, dh3.to(dH_ptr.dtype.element_ty), mask=mask)

        tl.atomic_add(dOm_ptr + s, tl.sum(tl.where(mask, dom_v, 0.0)))
        tl.atomic_add(dOm0_ptr + s, tl.sum(tl.where(mask, dom0_v, 0.0)))
        tl.atomic_add(dGam_ptr + s, tl.sum(tl.where(mask, dgam_v, 0.0)))


# ============================================================================
# PyTorch Autograd Wrappers (with strict input validation)
# ============================================================================
def _validate_qattn_inputs(q, k, v, rates, powers):
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"Expected 4D (B, H, T, D) tensors, got q={q.shape}, k={k.shape}, v={v.shape}")
    if not (q.shape == k.shape == v.shape):
        raise ValueError(f"Mismatched Q/K/V shapes: {q.shape}, {k.shape}, {v.shape}")
    if not (q.device == k.device == v.device == rates.device == powers.device):
        raise ValueError("All inputs must be on the same device")
    if q.dtype not in (torch.float16, torch.bfloat16, torch.float32) or not (q.dtype == k.dtype == v.dtype):
        raise ValueError(f"Unsupported or mismatched dtypes: q={q.dtype}, k={k.dtype}, v={v.dtype}")
    B, H, T, D = q.shape
    if rates.numel() != H or powers.numel() != H:
        raise ValueError(f"rates ({rates.numel()}) and powers ({powers.numel()}) must have H={H} elements")
    if T < 1 or D < 1 or D > 128:
        raise ValueError(f"Unsupported T={T}, D={D} (require T>=1, 1<=D<=128)")


class _TritonSU2QuarticAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, rates, powers):
        _validate_qattn_inputs(q, k, v, rates, powers)
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        rates_f = rates.float().contiguous().view(-1)
        powers_f = powers.float().contiguous().view(-1)

        B, H, T, D = q.shape
        is_fp32 = (q.element_size() == 4)
        BLOCK_M = 32 if is_fp32 else 64
        BLOCK_N = 32
        NUM_STAGES = 1 if is_fp32 else 2
        BLOCK_D = max(16, triton.next_power_of_2(D))

        out = torch.empty_like(v)
        log2_L = torch.empty((B, H, T), device=q.device, dtype=torch.float32)

        grid = (triton.cdiv(T, BLOCK_M), B * H)
        _su2_qattn_fwd_kernel[grid](
            q, k, v, rates_f, powers_f, out, log2_L,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            log2_L.stride(0), log2_L.stride(1), log2_L.stride(2),
            H, T, D,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D, IS_FP32=is_fp32,
            num_warps=4, num_stages=NUM_STAGES,
        )
        ctx.save_for_backward(q, k, v, out, log2_L, rates_f, powers_f)
        ctx.block_d = BLOCK_D
        ctx.rates_shape = rates.shape
        ctx.powers_shape = powers.shape
        ctx.rates_dtype = rates.dtype
        ctx.powers_dtype = powers.dtype
        return out

    @staticmethod
    def backward(ctx, do):
        q, k, v, out, log2_L, rates_f, powers_f = ctx.saved_tensors
        do = do.contiguous()
        B, H, T, D = q.shape
        is_fp32 = (q.element_size() == 4)
        BLOCK_M = 32 if is_fp32 else 64
        BLOCK_N = 32
        BLOCK_D = ctx.block_d

        delta = torch.empty((B, H, T), device=q.device, dtype=torch.float32)
        grid_m = (triton.cdiv(T, BLOCK_M), B * H)
        _su2_qattn_bwd_preprocess[grid_m](
            out, do, delta,
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            do.stride(0), do.stride(1), do.stride(2), do.stride(3),
            delta.stride(0), delta.stride(1), delta.stride(2),
            H, T, D,
            BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D,
            num_warps=4,
        )

        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        drates = torch.zeros_like(rates_f)
        dpowers = torch.zeros_like(powers_f)

        BM_KV = 32
        BN_KV = 32
        grid_n = (triton.cdiv(T, BN_KV), B * H)
        _su2_qattn_bwd_dkv_kernel[grid_n](
            q, k, v, do, log2_L, delta, rates_f, powers_f,
            dk, dv, drates, dpowers,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            do.stride(0), do.stride(1), do.stride(2), do.stride(3),
            log2_L.stride(0), log2_L.stride(1), log2_L.stride(2),
            H, T, D,
            BLOCK_M=BM_KV, BLOCK_N=BN_KV, BLOCK_D=BLOCK_D, IS_FP32=is_fp32,
            num_warps=4, num_stages=1 if is_fp32 else 2,
        )

        _su2_qattn_bwd_dq_kernel[grid_m](
            q, k, v, do, log2_L, delta, rates_f, powers_f, dq,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            do.stride(0), do.stride(1), do.stride(2), do.stride(3),
            log2_L.stride(0), log2_L.stride(1), log2_L.stride(2),
            H, T, D,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=BLOCK_D, IS_FP32=is_fp32,
            num_warps=4, num_stages=1 if is_fp32 else 2,
        )
        return (
            dq, dk, dv,
            drates.to(ctx.rates_dtype).view(ctx.rates_shape),
            dpowers.to(ctx.powers_dtype).view(ctx.powers_shape),
        )


class _TritonSU2SpinorStepFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, H, omega, omega0, gamma, dt):
        if q.shape != H.shape or q.shape[-1] != 4 or q.ndim < 2:
            raise ValueError(f"Expected matching (..., S, 4) tensors, got q={q.shape}, H={H.shape}")
        orig_shape = q.shape
        S = orig_shape[-2]
        if not (omega.numel() == S and omega0.numel() == S and gamma.numel() == S):
            raise ValueError(f"Expected S={S} spinor scalars, got {omega.numel()}, {omega0.numel()}, {gamma.numel()}")
        N_bt = q.numel() // (S * 4)

        q_flat = q.contiguous().view(N_bt, S, 4)
        H_flat = H.contiguous().view(N_bt, S, 4)
        om_1d = omega.contiguous().view(S).float()
        om0_1d = omega0.contiguous().view(S).float()
        gam_1d = gamma.contiguous().view(S).float()

        out = torch.empty_like(q_flat)
        BLOCK_BT = 128
        grid = (triton.cdiv(N_bt, BLOCK_BT), S)
        _su2_spinor_step_fwd_kernel[grid](
            q_flat, H_flat, om_1d, om0_1d, gam_1d, out,
            N_bt, S, float(dt),
            BLOCK_BT=BLOCK_BT, num_warps=4,
        )
        ctx.save_for_backward(q_flat, H_flat, om_1d, om0_1d, gam_1d)
        ctx.dt = float(dt)
        ctx.orig_shape = orig_shape
        ctx.param_shapes = (omega.shape, omega0.shape, gamma.shape)
        ctx.param_dtypes = (omega.dtype, omega0.dtype, gamma.dtype)
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, dy):
        q_flat, H_flat, om_1d, om0_1d, gam_1d = ctx.saved_tensors
        N_bt, S, _ = q_flat.shape
        dy_flat = dy.contiguous().view(N_bt, S, 4)

        dq = torch.empty_like(q_flat)
        dH = torch.empty_like(H_flat)
        dom = torch.zeros_like(om_1d)
        dom0 = torch.zeros_like(om0_1d)
        dgam = torch.zeros_like(gam_1d)

        BLOCK_BT = 128
        grid = (triton.cdiv(N_bt, BLOCK_BT), S)
        _su2_spinor_step_bwd_kernel[grid](
            q_flat, H_flat, om_1d, om0_1d, gam_1d, dy_flat,
            dq, dH, dom, dom0, dgam,
            N_bt, S, ctx.dt,
            BLOCK_BT=BLOCK_BT, num_warps=4,
        )
        sh_om, sh_om0, sh_gam = ctx.param_shapes
        dt_om, dt_om0, dt_gam = ctx.param_dtypes
        return (
            dq.view(ctx.orig_shape),
            dH.view(ctx.orig_shape),
            dom.to(dt_om).view(sh_om),
            dom0.to(dt_om0).view(sh_om0),
            dgam.to(dt_gam).view(sh_gam),
            None,
        )


def triton_su2_quartic_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rates: torch.Tensor,
    powers: torch.Tensor,
) -> torch.Tensor:
    if HAS_TRITON and q.is_cuda:
        return _TritonSU2QuarticAttnFn.apply(q, k, v, rates, powers)
    _validate_qattn_inputs(q, k, v, rates, powers)
    return ref_su2_quartic_attn(q, k, v, rates, powers)


def triton_su2_spinor_step(
    q: torch.Tensor,
    H: torch.Tensor,
    omega: torch.Tensor,
    omega0: torch.Tensor,
    gamma: torch.Tensor,
    dt: float = 0.5,
    noise_std: float = 0.0,
) -> torch.Tensor:
    if noise_std > 0.0:
        H = H + (noise_std / math.sqrt(dt)) * torch.randn_like(H)
    if HAS_TRITON and q.is_cuda:
        return _TritonSU2SpinorStepFn.apply(q, H, omega, omega0, gamma, dt)
    return ref_su2_spinor_step(q, H, omega, omega0, gamma, dt=dt, noise_std=0.0)
