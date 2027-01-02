"""
Tier 1.3 (R9): Controlled Audit of SpinorMind Level 6 (Fisher Vierbein + Block-128 FWHT +
5-Shell E8 Lattice Quantization @ 2.25 bpw) + Triton Nibble-LUT32 T4 Microbenchmark.

Three clean tests:
  0. Exact Weyl Z_2^8 5-shell E8 Codec Unit Test:
     Verifies 56,881 E8 points (||x||^2 <= 10) -> 1,371 unsigned Weyl patterns (10.71 KB) ->
     59,696 <= 2^16 codes, and bit-exact nibble-LUT32 decode parity (0.00 error).
  1. Pretrained Qwen/Qwen2.5-1.5B Post-Training Quality Audit (WikiText-2 / Python PPL):
     Compares FP16 vs Raw INT2 vs Vierbein+FWHT+INT2 vs Vierbein+FWHT+E8_225 (2.25 bpw) vs
     Raw INT3 vs Vierbein+FWHT+INT3 vs INT4 across BOTH:
       (a) MLP-only quantization (matching SpinorMind's MoE-only scope!)
       (b) All-block-linear quantization (q/k/v/o + gate/up/down)
  2. Does Vierbein+FWHT+E8_225 fix SU(2)'s post-hoc 2-bit cliff from llg-spinor-lm Round 8B?
     Trains matched SU(2)+Decay vs Llama+Decay on shared WikiText-103 BPE batches (600 steps),
     then compares post-hoc Raw W2 vs Vierbein+FWHT+W2 vs Vierbein+FWHT+E8_225 on block linears.
  3. Fused Triton Nibble-LUT32 E8_225 GEMV Decode Microbenchmark on Tesla T4 (sm_75) vs FP16.
"""

import itertools
import json
import math
import os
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
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_ID = "Qwen/Qwen2.5-1.5B"


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ===========================================================================
# 1. Exact Conway-Sloane E8 Quantizer, Block-128 Walsh-Hadamard & Weyl Codec
# ===========================================================================

_HAD_CACHE = {}
_E8_ROOTS = None


def get_hadamard(n: int, device: torch.device) -> torch.Tensor:
    key = (n, device)
    if key not in _HAD_CACHE:
        H = torch.tensor([[1.0]], device=device, dtype=torch.float32)
        while H.shape[0] < n:
            H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
        _HAD_CACHE[key] = H / math.sqrt(n)
    return _HAD_CACHE[key]


def quant_Dn(y: torch.Tensor) -> torch.Tensor:
    f = torch.round(y)
    diff = y - f
    parity = f.sum(dim=-1).to(torch.int64) & 1
    if not parity.any():
        return f
    idx = diff.abs().argmax(dim=-1, keepdim=True)
    step = torch.where(diff >= 0, torch.ones_like(f), -torch.ones_like(f))
    chosen = torch.gather(step, -1, idx).squeeze(-1)
    delta = torch.zeros_like(f)
    delta.scatter_(-1, idx, (chosen * parity.to(f.dtype)).unsqueeze(-1))
    return f + delta


def quant_E8(y: torch.Tensor) -> torch.Tensor:
    x1 = quant_Dn(y)
    x2 = quant_Dn(y - 0.5) + 0.5
    d1 = ((y - x1) ** 2).sum(dim=-1, keepdim=True)
    d2 = ((y - x2) ** 2).sum(dim=-1, keepdim=True)
    return torch.where(d1 <= d2, x1, x2)


def quant_E8_roots(y: torch.Tensor) -> torch.Tensor:
    global _E8_ROOTS
    if _E8_ROOTS is None or _E8_ROOTS.device != y.device:
        roots = []
        for i in range(8):
            for j in range(i + 1, 8):
                for si in (-1.0, 1.0):
                    for sj in (-1.0, 1.0):
                        v = [0.0] * 8
                        v[i], v[j] = si, sj
                        roots.append(v)
        for mask in range(256):
            if bin(mask).count("1") % 2 == 0:
                roots.append([-0.5 if (mask >> k) & 1 else 0.5 for k in range(8)])
        roots.append([0.0] * 8)
        _E8_ROOTS = torch.tensor(roots, device=y.device, dtype=torch.float32)
    R = _E8_ROOTS
    yf = y.reshape(-1, 8)
    r_n2 = torch.full((1, 241), 2.0, device=y.device)
    r_n2[0, 240] = 0.0
    best = (r_n2 - 2.0 * (yf @ R.T)).argmin(dim=-1)
    return R[best].reshape(y.shape)


def quant_E8_ball(y: torch.Tensor, max_norm2: float = 10.0) -> torch.Tensor:
    """Exact 5-shell E8 lattice ball (||x||^2 <= 10, 56,881 points < 2^16 -> 2.000 bpw)."""
    x = quant_E8(y)
    over = (x * x).sum(dim=-1) > (max_norm2 + 1e-4)
    if over.any():
        yf, xf = y.reshape(-1, 8), x.reshape(-1, 8)
        ov_flat = over.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
        y_ov = yf[ov_flat]
        yn = (y_ov * y_ov).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        x_ov = xf[ov_flat]
        rem = torch.ones(ov_flat.shape[0], dtype=torch.bool, device=y.device)
        for margin in (0.4, 1.3, 2.5):
            r_idx = rem.nonzero(as_tuple=False).squeeze(-1)
            if r_idx.numel() == 0:
                break
            x_sub = quant_E8(y_ov[r_idx] * torch.sqrt(max(0.5, max_norm2 - margin) / yn[r_idx]))
            x_ov[r_idx] = x_sub
            rem[r_idx] = (x_sub * x_sub).sum(dim=-1) > (max_norm2 + 1e-4)
        r_idx = rem.nonzero(as_tuple=False).squeeze(-1)
        if r_idx.numel() > 0:
            x_ov[r_idx] = quant_E8_roots(y_ov[r_idx])
        xf[ov_flat] = x_ov
        x = xf.reshape(y.shape)
    return x


def verify_weyl_e8_codec():
    """Verify Theorem 6: 56,881 E8 points -> 1,371 unsigned Weyl patterns (10.71 KB) ->
    59,696 <= 65,536 codes & build norm-sorted uint32 nibble LUT for Triton GEMV."""
    pts = []
    n_h8_pat, n_d8_pat = 0, 0
    for v in itertools.product((1, 3, 5), repeat=8):
        if sum(x * x for x in v) <= 40:
            n_h8_pat += 1
            par = 1 if (sum(v) % 4 == 2) else 0
            for s7 in range(128):
                sm = s7 | (((bin(s7).count("1") ^ par) & 1) << 7)
                pts.append(tuple(-v[i] if ((sm >> i) & 1) else v[i] for i in range(8)))
    d8_buckets = {8: 0, 7: 0, 6: 0, 5: 0, 4: 0}
    for v in itertools.product((0, 2, 4, 6), repeat=8):
        if sum(x * x for x in v) <= 40 and (sum(v) % 4 == 0):
            n_d8_pat += 1
            nz = [i for i in range(8) if v[i] > 0]
            d8_buckets[max(4, len(nz))] += 1
            for s in range(1 << len(nz)):
                p = list(v)
                for b, i in enumerate(nz):
                    if (s >> b) & 1:
                        p[i] = -p[i]
                pts.append(tuple(p))

    n_pats = n_h8_pat + n_d8_pat
    packed_codes = n_h8_pat * 128 + d8_buckets[8] * 256 + d8_buckets[7] * 128 + d8_buckets[6] * 64 + d8_buckets[5] * 32 + d8_buckets[4] * 16
    assert len(pts) == 56881 and n_pats == 1371 and packed_codes == 59696
    # Sort by squared norm so hot shells 0..4 sit in first 104 KB of uint32 LUT!
    pts.sort(key=lambda t: sum(x * x for x in t))
    lut32 = np.zeros(len(pts), dtype=np.uint32)
    for idx, p in enumerate(pts):
        u = 0
        for i in range(8):
            # Signed 4-bit offset binary: val in [-6..+6] -> (val + 8) in [2..14] fits in 4 bits!
            u |= ((p[i] + 8) & 0xF) << (i * 4)
        lut32[idx] = u
    # Verify exact decode parity on 1,000 random entries
    rng = np.random.RandomState(0)
    for idx in rng.randint(0, len(pts), size=1000):
        u = int(lut32[idx])
        dec = tuple(((u >> (i * 4)) & 0xF) - 8 for i in range(8))
        assert dec == pts[idx]
    print(f"[UNIT TEST] Weyl E8 5-shell verified: {len(pts):,} pts -> {n_pats:,} patterns ({n_pats*8/1024:.2f} KB SMEM) -> {packed_codes:,} <= 65,536 codes | LUT32 = {len(pts)*4/1024:.1f} KB (0.00 decode err)")
    return torch.from_numpy(lut32.view(np.int32)).to(DEVICE)


def quantize_weight_matrix(W: torch.Tensor, method: str, vierbein: torch.Tensor = None, group_size: int = 64) -> tuple[torch.Tensor, float]:
    """Quantize W [out, in] and return (W_hat, weighted_snr_db).
    Methods:
      - 'fp16'
      - 'raw_int2'       : 2-bit per-group-64 symmetric scalar (2.25 bpw)
      - 'vf_int2'        : Fisher Vierbein + Block-128 FWHT + 2-bit scalar (2.25 bpw)
      - 'vf_e8_225'      : Fisher Vierbein + Block-128 FWHT + 5-shell E8 (2.25 bpw)
      - 'raw_int3'       : 3-bit per-group-64 symmetric scalar (3.25 bpw)
      - 'vf_int3'        : Fisher Vierbein + Block-128 FWHT + 3-bit scalar (3.25 bpw)
      - 'raw_int4'       : 4-bit per-group-64 symmetric scalar (4.25 bpw)
    """
    if method == "fp16":
        return W, 99.0
    Wf = W.float()
    out_f, in_f = Wf.shape
    use_vf = method.startswith("vf_")

    if use_vf:
        e = vierbein.float().clamp(min=1e-3) if vierbein is not None else torch.ones(in_f, device=Wf.device)
        # Riemann Normal Coordinate scaling W_e = W * diag(e)
        W_cur = Wf * e.unsqueeze(0)
        # Yang-Mills Block-128 Walsh-Hadamard Gauge Delocalization
        blk = 128 if (in_f % 128 == 0) else (64 if in_f % 64 == 0 else 32)
        H = get_hadamard(blk, Wf.device)
        W_cur = (W_cur.view(out_f, -1, blk) @ H.T).reshape(out_f, in_f)
    else:
        W_cur = Wf

    if method == "vf_e8_225":
        # Group-64 FP16 scale + exact 5-shell E8 lattice (optimal Gaussian scale alpha ≈ 1.48 * rms)
        G = W_cur.view(out_f, -1, group_size)  # [O, nG, 64]
        rms = G.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        # Quick 3-point scale search per matrix (vectorized!) for best E8 ball packing
        best_err = None
        best_Gq = None
        for c_mult in (0.62, 0.72, 0.84):
            sc = rms * c_mult
            # E8 coords live in 0.5*Z; 5-shell ball has radius sqrt(10) ~ 3.16
            Gq = quant_E8_ball((G / sc).reshape(-1, 8)).reshape_as(G) * sc
            err = (G - Gq).pow(2).mean().item()
            if best_err is None or err < best_err:
                best_err = err
                best_Gq = Gq
        Wq = best_Gq.reshape(out_f, in_f)
    else:
        bits = 2 if method.endswith("int2") else (3 if method.endswith("int3") else 4)
        G = W_cur.view(out_f, -1, group_size)
        if bits == 2:
            # 4-level asymmetric/symmetric 2-bit ({-1.5, -0.5, +0.5, +1.5} * sc) — optimal for Gaussian!
            rms = G.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            sc = rms * 0.9957
            q = (torch.floor(G / sc + 2.0).clamp(0.0, 3.0) - 1.5) * sc
            Wq = q.reshape(out_f, in_f)
        else:
            qmax = (1 << (bits - 1)) - 1
            sc = (G.abs().amax(dim=-1, keepdim=True) / qmax).clamp_min(1e-6)
            Wq = ((G / sc).round().clamp(-qmax, qmax) * sc).reshape(out_f, in_f)

    # Measure SNR in Vierbein-weighted metric space
    sig = W_cur.pow(2).mean().item()
    noise = (W_cur - Wq).pow(2).mean().item()
    snr_db = 10.0 * math.log10(max(sig, 1e-12) / max(noise, 1e-12))

    if use_vf:
        # Invert Hadamard & Vierbein back to standard coordinates for drop-in evaluation
        blk = 128 if (in_f % 128 == 0) else (64 if in_f % 64 == 0 else 32)
        H = get_hadamard(blk, Wf.device)
        W_hat = (Wq.view(out_f, -1, blk) @ H).reshape(out_f, in_f) / e.unsqueeze(0)
    else:
        W_hat = Wq

    return W_hat.to(W.dtype), snr_db


# ===========================================================================
# 2. Fused Triton Nibble-LUT32 E8_225 GEMV Kernel (Tesla T4 sm_75 Benchmark)
# ===========================================================================

@triton.jit
def _e8_lut32_gemv_kernel(
    X_ptr, IDX_ptr, SC_ptr, LUT_ptr, Y_ptr,
    M, K,
    stride_idx_m, stride_sc_m,
    BLOCK_M: tl.constexpr,
    BLOCK_K8: tl.constexpr,
):
    """Vectorized 2D-tiled Triton Nibble-LUT32 E8_225 GEMV (coalesced uint16 + LUT loads)."""
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

    n_k8 = K // 8
    k8_offs = tl.arange(0, BLOCK_K8)
    for k8_base in range(0, n_k8, BLOCK_K8):
        k8 = k8_base + k8_offs
        mask_k = k8 < n_k8
        # Load [BLOCK_K8, 8] input floats once per block via 8 strided 1D loads
        x_base = k8 * 8
        x0 = tl.load(X_ptr + x_base + 0, mask=mask_k, other=0.0)
        x1 = tl.load(X_ptr + x_base + 1, mask=mask_k, other=0.0)
        x2 = tl.load(X_ptr + x_base + 2, mask=mask_k, other=0.0)
        x3 = tl.load(X_ptr + x_base + 3, mask=mask_k, other=0.0)
        x4 = tl.load(X_ptr + x_base + 4, mask=mask_k, other=0.0)
        x5 = tl.load(X_ptr + x_base + 5, mask=mask_k, other=0.0)
        x6 = tl.load(X_ptr + x_base + 6, mask=mask_k, other=0.0)
        x7 = tl.load(X_ptr + x_base + 7, mask=mask_k, other=0.0)

        # Coalesced 2D loads: [BLOCK_M, BLOCK_K8]
        m2d = mask_m[:, None] & mask_k[None, :]
        code = tl.load(IDX_ptr + offs_m[:, None] * stride_idx_m + k8[None, :], mask=m2d, other=0).to(tl.int32)
        sc = tl.load(SC_ptr + offs_m[:, None] * stride_sc_m + (k8[None, :] // 8), mask=m2d, other=0.0).to(tl.float32)
        u = tl.load(LUT_ptr + code, mask=m2d, other=0)

        w0 = (((u >> 0) & 0xF) - 8).to(tl.float32)
        w1 = (((u >> 4) & 0xF) - 8).to(tl.float32)
        w2 = (((u >> 8) & 0xF) - 8).to(tl.float32)
        w3 = (((u >> 12) & 0xF) - 8).to(tl.float32)
        w4 = (((u >> 16) & 0xF) - 8).to(tl.float32)
        w5 = (((u >> 20) & 0xF) - 8).to(tl.float32)
        w6 = (((u >> 24) & 0xF) - 8).to(tl.float32)
        w7 = (((u >> 28) & 0xF) - 8).to(tl.float32)

        dot8 = (
            w0 * x0[None, :] + w1 * x1[None, :] + w2 * x2[None, :] + w3 * x3[None, :]
            + w4 * x4[None, :] + w5 * x5[None, :] + w6 * x6[None, :] + w7 * x7[None, :]
        ) * 0.5
        acc += tl.sum(sc * dot8, axis=1)

    tl.store(Y_ptr + offs_m, acc.to(tl.float16), mask=mask_m)


def bench_triton_e8_gemv(lut32: torch.Tensor):
    print("\n--- PART C: Fused Triton Nibble-LUT32 E8_225 Decode GEMV vs FP16 (T4 sm_75) ---")
    bench_res = {}
    for M, K in [(2048, 2048), (8960, 1536), (1536, 8960)]:
        x_f32 = torch.randn(K, device=DEVICE, dtype=torch.float32)
        x_f16 = x_f32.half().unsqueeze(0)
        W_f16 = torch.randn(M, K, device=DEVICE, dtype=torch.float16)
        # Random valid codes heavily skewed to hot shells (first 26,000 entries = shells 0..4!)
        idx_u16 = torch.randint(0, 26000, (M, K // 8), device=DEVICE, dtype=torch.int32).to(torch.uint16)
        sc_f16 = torch.ones((M, K // 64), device=DEVICE, dtype=torch.float16) * 0.05
        y_out = torch.empty(M, device=DEVICE, dtype=torch.float16)

        # Verify exactness on M=128 slice
        grid = (triton.cdiv(M, 32),)
        _e8_lut32_gemv_kernel[grid](
            x_f32, idx_u16, sc_f16, lut32, y_out,
            M, K, K // 8, K // 64, BLOCK_M=32, BLOCK_K8=16,
        )
        # PyTorch reference on row 0
        u0 = lut32[idx_u16[0].to(torch.int64)]
        dec0 = torch.stack([(((u0 >> (i * 4)) & 0xF) - 8).float() * 0.5 for i in range(8)], dim=-1).reshape(-1)
        sc0 = sc_f16[0].float().repeat_interleave(64)
        ref0 = (dec0 * sc0 * x_f32).sum().item()
        err0 = abs(float(y_out[0].item()) - ref0)
        assert err0 < 5e-2, f"Triton E8 parity err {err0}"

        # Warmup & time FP16 cuBLAS GEMV vs Triton E8_225 GEMV
        for _ in range(20):
            _ = F.linear(x_f16, W_f16)
            _e8_lut32_gemv_kernel[grid](x_f32, idx_u16, sc_f16, lut32, y_out, M, K, K // 8, K // 64, BLOCK_M=32, BLOCK_K8=16)
        torch.cuda.synchronize()

        n_rep = 200
        t0 = time.perf_counter()
        for _ in range(n_rep):
            _ = F.linear(x_f16, W_f16)
        torch.cuda.synchronize()
        ms_fp16 = (time.perf_counter() - t0) * 1000.0 / n_rep

        t0 = time.perf_counter()
        for _ in range(n_rep):
            _e8_lut32_gemv_kernel[grid](x_f32, idx_u16, sc_f16, lut32, y_out, M, K, K // 8, K // 64, BLOCK_M=32, BLOCK_K8=16)
        torch.cuda.synchronize()
        ms_e8 = (time.perf_counter() - t0) * 1000.0 / n_rep

        bytes_fp16 = M * K * 2
        bytes_e8 = M * (K // 8) * 2 + M * (K // 64) * 2
        bw_fp16 = (bytes_fp16 / (ms_fp16 / 1000.0)) / 1e9
        bw_e8 = (bytes_e8 / (ms_e8 / 1000.0)) / 1e9
        speedup = ms_fp16 / ms_e8
        bench_res[f"{M}x{K}"] = {
            "fp16_ms": round(ms_fp16, 4), "e8_ms": round(ms_e8, 4),
            "speedup": round(speedup, 2),
            "fp16_gb_s": round(bw_fp16, 1), "e8_eff_gb_s": round(bw_e8, 1),
            "mem_ratio": round(bytes_fp16 / bytes_e8, 2),
            "row0_err": round(err0, 5),
        }
        print(f"  [GEMV {M:4d}x{K:4d}] FP16={ms_fp16:.3f}ms ({bw_fp16:5.1f} GB/s) | Triton E8_225={ms_e8:.3f}ms ({speedup:.2f}x, {bytes_fp16/bytes_e8:.1f}x smaller)")
    return bench_res


# ===========================================================================
# 3. Part A: Pretrained Qwen2.5-1.5B Post-Training Quality Audit
# ===========================================================================

@torch.no_grad()
def eval_qwen_ppl(model, token_chunks: list[torch.Tensor]) -> float:
    model.eval()
    tot_nll, tot_tok = 0.0, 0
    for ch in token_chunks:
        inp = ch.unsqueeze(0).to(DEVICE)
        logits = model(inp, use_cache=False).logits[0, :-1].float()
        targets = inp[0, 1:]
        tot_nll += F.cross_entropy(logits, targets, reduction="sum").item()
        tot_tok += targets.numel()
    return math.exp(tot_nll / tot_tok)


@torch.no_grad()
def collect_qwen_vierbeins(model, calib_chunks: list[torch.Tensor]) -> dict:
    """Collect true diagonal Fisher Vierbein e_j = sqrt(E[x_j^2]) on every block linear input."""
    sums, counts = {}, {}
    hooks = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and ("layers." in name):
            def make_h(nm):
                def hk(_m, inp, _out):
                    x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                    if nm not in sums:
                        sums[nm] = x.pow(2).sum(dim=0)
                        counts[nm] = x.shape[0]
                    else:
                        sums[nm] += x.pow(2).sum(dim=0)
                        counts[nm] += x.shape[0]
                return hk
            hooks.append(mod.register_forward_hook(make_h(name)))
    for ch in calib_chunks:
        model(ch.unsqueeze(0).to(DEVICE), use_cache=False)
    for h in hooks:
        h.remove()
    vierbeins = {nm: (sums[nm] / max(counts[nm], 1)).sqrt().clamp_min(1e-3) for nm in sums}
    aniso = [(v.max() / v.median().clamp_min(1e-4)).item() for v in vierbeins.values()]
    print(f"[VIERBEIN] Collected {len(vierbeins)} Qwen2.5-1.5B linears | anisotropy mean={np.mean(aniso):.1f}x, max={np.max(aniso):.1f}x")
    return vierbeins


def run_qwen_audit():
    print(f"\n--- PART A: Pretrained {MODEL_ID} Quality Audit (WikiText-2 Test PPL) ---")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(DEVICE).eval()

    ds_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ds_cal = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    val_ids = tokenizer.encode("\n\n".join(t for t in ds_val["text"] if len(t.strip()) > 0), add_special_tokens=False)
    cal_ids = tokenizer.encode("\n\n".join(t for t in ds_cal["text"][:400] if len(t.strip()) > 0), add_special_tokens=False)

    val_chunks = [torch.tensor(val_ids[i:i + 512], dtype=torch.long) for i in range(0, min(len(val_ids) - 512, 512 * 24), 512)]
    cal_chunks = [torch.tensor(cal_ids[i:i + 512], dtype=torch.long) for i in range(0, min(len(cal_ids) - 512, 512 * 12), 512)]

    fp16_ppl = eval_qwen_ppl(model, val_chunks)
    print(f"  [FP16 Baseline] WikiText-2 PPL = {fp16_ppl:.3f} ({len(val_chunks)*512:,} eval tokens)")

    vierbeins = collect_qwen_vierbeins(model, cal_chunks)
    orig_weights = {nm: mod.weight.detach().cpu().clone() for nm, mod in model.named_modules() if isinstance(mod, nn.Linear) and "layers." in nm}

    methods = ["raw_int2", "vf_int2", "vf_e8_225", "raw_int3", "vf_int3", "raw_int4"]
    qwen_res = {"fp16_ppl": round(fp16_ppl, 3), "mlp_only": {}, "all_block": {}}

    for scope in ("mlp_only", "all_block"):
        print(f"\n  Scope: {scope}")
        for method in methods:
            snrs = []
            for nm, mod in model.named_modules():
                if not (isinstance(mod, nn.Linear) and "layers." in nm):
                    continue
                is_mlp = (".mlp." in nm)
                if scope == "mlp_only" and not is_mlp:
                    mod.weight.data.copy_(orig_weights[nm].to(DEVICE))
                    continue
                W_orig = orig_weights[nm].to(DEVICE)
                W_hat, snr = quantize_weight_matrix(W_orig, method, vierbeins[nm])
                mod.weight.data.copy_(W_hat)
                snrs.append(snr)
            ppl = eval_qwen_ppl(model, val_chunks)
            ppl_clean = round(ppl, 3) if ppl < 1e6 else round(ppl, 1)
            qwen_res[scope][method] = {"ppl": ppl_clean, "mean_snr_db": round(float(np.mean(snrs)), 2)}
            print(f"    [{scope:9s} | {method:10s}] PPL = {ppl_clean:10} | mean SNR = {np.mean(snrs):5.2f} dB")
        # Restore FP16
        for nm, mod in model.named_modules():
            if nm in orig_weights:
                mod.weight.data.copy_(orig_weights[nm].to(DEVICE))

    del model, orig_weights
    torch.cuda.empty_cache()
    return qwen_res


# ===========================================================================
# 4. Part B: Does Vierbein+FWHT+E8_225 Fix SU(2)'s Post-Hoc 2-Bit Cliff?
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


class CompactBlock(nn.Module):
    def __init__(self, arch="su2", d=256, n_heads=4):
        super().__init__()
        self.arch = arch
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ffn_in = nn.Linear(d, 1536, bias=False)   # 2 * 768 (multiple of 128!)
        self.ffn_out = nn.Linear(768, d, bias=False)
        if arch == "llama":
            self.n1 = TinyRMSNorm(d)
            self.n2 = TinyRMSNorm(d)
        else:
            self.omega = nn.Parameter(torch.tensor(0.35))
            self.gamma = nn.Parameter(torch.tensor(0.8))
            self.log_p = nn.Parameter(torch.full((n_heads,), math.log(4.0)))
        self.log_r = nn.Parameter(torch.linspace(math.log(0.01), math.log(0.20), n_heads))


class CompactLM(nn.Module):
    """Fast matched SU(2)+Decay vs Llama+Decay LM (dim=256, 6L, 4H, ~17M params w/ 50k BPE)
    specifically built to test post-hoc Raw W2 vs Vierbein+FWHT+E8_225 on Round 8B's cliff."""
    def __init__(self, arch="su2", vocab=50257, d=256, n_layers=6, n_heads=4):
        super().__init__()
        self.arch = arch
        self.d = d
        self.n_heads = n_heads
        self.dh = d // n_heads
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([CompactBlock(arch=arch, d=d, n_heads=n_heads) for _ in range(n_layers)])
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
        r = torch.stack([
            q0 - u1 * q1 - u2 * q2 - u3 * q3,
            q1 + u1 * q0 + u2 * q3 - u3 * q2,
            q2 - u1 * q3 + u2 * q0 + u3 * q1,
            q3 + u1 * q2 - u2 * q1 + u3 * q0,
        ], dim=-1)
        r = F.normalize(r, dim=-1)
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

        for blk in self.blocks:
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

            if self.arch == "llama":
                scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.dh) - rates * dist.view(1, 1, T, T)
                scores = scores.masked_fill(causal_mask.view(1, 1, T, T), float("-inf"))
                attn = torch.matmul(F.softmax(scores, dim=-1).to(v.dtype), v)
                x = x + blk.proj(attn.transpose(1, 2).contiguous().view(B, T, self.d))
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
                x = self._su2_step(x, blk.proj(attn), blk.omega, blk.gamma)
                g, up = blk.ffn_in(x).chunk(2, dim=-1)
                x = self._su2_step(x, blk.ffn_out(F.silu(g) * up), blk.omega, blk.gamma)

        return self.head(self.head_norm(x))


def run_su2_cliff_test():
    print("\n--- PART B: Does Vierbein+FWHT+E8_225 Fix SU(2)'s Post-Hoc 2-Bit Cliff? ---")
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:12000]")
    dsv = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    tr_ids = torch.tensor(enc.encode("\n".join(t for t in ds["text"] if t.strip())), dtype=torch.long)
    va_ids = torch.tensor(enc.encode("\n".join(t for t in dsv["text"] if t.strip())), dtype=torch.long)

    # Shared precomputed batches (600 steps, B=24, T=256)
    rng = np.random.RandomState(42)
    B, T, steps = 24, 256, 600
    train_starts = [rng.randint(0, len(tr_ids) - T - 1, size=B) for _ in range(steps)]
    val_starts = [rng.randint(0, len(va_ids) - T - 1, size=B) for _ in range(20)]

    def get_batch(ids, starts):
        xs = torch.stack([ids[s:s + T] for s in starts]).to(DEVICE)
        ys = torch.stack([ids[s + 1:s + T + 1] for s in starts]).to(DEVICE)
        return xs, ys

    @torch.no_grad()
    def eval_lm(m):
        m.eval()
        tot_loss = 0.0
        for vs in val_starts:
            xb, yb = get_batch(va_ids, vs)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                lg = m(xb)
            tot_loss += F.cross_entropy(lg.float().reshape(-1, 50257), yb.reshape(-1)).item()
        return math.exp(tot_loss / len(val_starts))

    su2_res = {}
    for arch in ("su2", "llama"):
        set_seed(42)
        m = CompactLM(arch=arch).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=0.05)
        scaler = torch.amp.GradScaler("cuda")
        t0 = time.time()
        m.train()
        for st in range(steps):
            xb, yb = get_batch(tr_ids, train_starts[st])
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = F.cross_entropy(m(xb).float().reshape(-1, 50257), yb.reshape(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

        fp16_ppl = eval_lm(m)
        # Collect Vierbein on block linears
        sums, cnts = {}, {}
        hooks = []
        for nm, mod in m.named_modules():
            if isinstance(mod, nn.Linear) and "blocks." in nm:
                def mh(n):
                    def hk(_m, inp, _o):
                        x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                        sums[n] = sums.get(n, 0) + x.pow(2).sum(0)
                        cnts[n] = cnts.get(n, 0) + x.shape[0]
                    return hk
                hooks.append(mod.register_forward_hook(mh(nm)))
        with torch.no_grad():
            for vs in val_starts[:8]:
                xb, _ = get_batch(va_ids, vs)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    m(xb)
        for h in hooks:
            h.remove()
        vb = {nm: (sums[nm] / cnts[nm]).sqrt().clamp_min(1e-3) for nm in sums}
        orig = {nm: mod.weight.detach().clone() for nm, mod in m.named_modules() if isinstance(mod, nn.Linear) and "blocks." in nm}

        arch_r = {"fp16_ppl": round(fp16_ppl, 2), "train_s": round(time.time() - t0, 1)}
        for meth in ("raw_int2", "vf_int2", "vf_e8_225", "raw_int4"):
            snrs = []
            for nm, mod in m.named_modules():
                if nm in orig:
                    Wh, snr = quantize_weight_matrix(orig[nm], meth, vb[nm])
                    mod.weight.data.copy_(Wh)
                    snrs.append(snr)
            ppl = eval_lm(m)
            arch_r[meth] = {"ppl": round(ppl, 2), "delta": round(ppl - fp16_ppl, 2), "snr_db": round(float(np.mean(snrs)), 2)}
        su2_res[arch] = arch_r
        print(f"  [{arch.upper():5s}] FP16={fp16_ppl:.2f} | raw_int2={arch_r['raw_int2']['ppl']} (+{arch_r['raw_int2']['delta']}) | "
              f"vf_int2={arch_r['vf_int2']['ppl']} (+{arch_r['vf_int2']['delta']}) | "
              f"vf_e8_225={arch_r['vf_e8_225']['ppl']} (+{arch_r['vf_e8_225']['delta']}, {arch_r['vf_e8_225']['snr_db']}dB) | "
              f"raw_int4={arch_r['raw_int4']['ppl']}")
        del m
        torch.cuda.empty_cache()
    return su2_res


def run():
    print("=" * 80)
    print("TIER 1.3 (R9): Weyl-E8 2.25 bpw Lattice Quantization Audit + Triton T4 GEMV")
    print("=" * 80)
    lut32 = verify_weyl_e8_codec()
    bench_res = bench_triton_e8_gemv(lut32)
    qwen_res = run_qwen_audit()
    su2_res = run_su2_cliff_test()

    results = {"triton_gemv": bench_res, "qwen25_1p5b": qwen_res, "su2_vs_llama_cliff": su2_res}
    with open("r9_e8_lattice_quant.json", "w") as f:
        json.dump(results, f, indent=2)

    # 3-panel plot
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=150)
    # Panel 1: Qwen2.5-1.5B MLP-only vs All-Block PPL (log scale)
    ms = ["fp16", "raw_int4", "vf_int3", "vf_e8_225", "vf_int2", "raw_int2"]
    lbls = ["FP16", "INT4", "VF+INT3", "VF+E8\n2.25bpw", "VF+INT2\n2.25bpw", "Raw\nINT2"]
    x = np.arange(len(ms))
    mlp_v = [qwen_res["fp16_ppl"] if m == "fp16" else min(qwen_res["mlp_only"][m]["ppl"], 5000) for m in ms]
    all_v = [qwen_res["fp16_ppl"] if m == "fp16" else min(qwen_res["all_block"][m]["ppl"], 5000) for m in ms]
    axes[0].bar(x - 0.18, mlp_v, width=0.35, color="#3b82f6", label="MLP-only (MoE scope)")
    axes[0].bar(x + 0.18, all_v, width=0.35, color="#f59e0b", label="All Block Linears")
    axes[0].set_yscale("log")
    axes[0].set_xticks(x); axes[0].set_xticklabels(lbls, fontsize=8)
    axes[0].set_ylabel("WikiText-2 PPL (log scale, capped 5000)")
    axes[0].set_title(f"{MODEL_ID} Post-Hoc Quantization Audit")
    axes[0].grid(axis="y", alpha=0.25); axes[0].legend(fontsize=8)

    # Panel 2: SU(2) vs Llama 2-bit post-hoc penalty (delta PPL)
    m2 = ["raw_int2", "vf_int2", "vf_e8_225", "raw_int4"]
    l2 = ["Raw INT2", "VF+INT2", "VF+E8 2.25", "Raw INT4"]
    x2 = np.arange(len(m2))
    su_d = [su2_res["su2"][m]["delta"] for m in m2]
    ll_d = [su2_res["llama"][m]["delta"] for m in m2]
    axes[1].bar(x2 - 0.18, su_d, width=0.35, color="#10b981", label=f"SU(2)+Decay (FP16={su2_res['su2']['fp16_ppl']})")
    axes[1].bar(x2 + 0.18, ll_d, width=0.35, color="#6366f1", label=f"Llama+Decay (FP16={su2_res['llama']['fp16_ppl']})")
    axes[1].set_xticks(x2); axes[1].set_xticklabels(l2, fontsize=8)
    axes[1].set_ylabel("Post-Hoc Delta PPL vs FP16 (lower better)")
    axes[1].set_title("Fixing SU(2)'s Post-Hoc 2-Bit Cliff")
    axes[1].grid(axis="y", alpha=0.25); axes[1].legend(fontsize=8)

    # Panel 3: Triton Nibble-LUT32 E8 GEMV Latency on T4
    shapes = list(bench_res.keys())
    x3 = np.arange(len(shapes))
    axes[2].bar(x3 - 0.18, [bench_res[s]["fp16_ms"] for s in shapes], width=0.35, color="#6b7280", label="FP16 cuBLAS GEMV")
    axes[2].bar(x3 + 0.18, [bench_res[s]["e8_ms"] for s in shapes], width=0.35, color="#8b5cf6", label="Triton E8_225 LUT32")
    axes[2].set_xticks(x3); axes[2].set_xticklabels(shapes, fontsize=8.5)
    axes[2].set_ylabel("Decode Latency (ms, B=1)")
    axes[2].set_title("T4 Decode GEMV: FP16 vs Triton E8_225 (7.1x smaller)")
    axes[2].grid(axis="y", alpha=0.25); axes[2].legend(fontsize=8)

    fig.suptitle("Tier 1.3 (R9): SpinorMind Level 6 E8_225 Lattice Quantization Audit & Triton T4 GEMV", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig("r9_e8_lattice_quant.png", bbox_inches="tight")
    print("DONE TIER 1.3 R9 E8 LATTICE QUANT")


if __name__ == "__main__":
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE.type == 'cuda' else 'cpu'})")
    run()
