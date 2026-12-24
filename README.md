# `llg-spinor-lm`: LLG-Inspired & Unit-Quaternion (`SU(2)`) Language Models

An 8-round empirical GPU study (Tesla T4) + **fused Triton kernels** exploring language models whose hidden states evolve through Landau–Lifshitz–Gilbert (LLG)-inspired rotations and unit-quaternion (`SU(2)`) updates, compared honestly against a matched **Llama-style Transformer (RoPE + SwiGLU + PyTorch causal SDPA)** with fair controls.

> **Architecture note:** Our best spinor architecture uses **softmax-free power-law attention with learned per-head distance decay** and a **SwiGLU network that generates a local spinor field** driving norm-preserving unit-quaternion updates (i.e., **no additive Euclidean FFN residual**, *not* MLP-free—the SwiGLU field network holds ~2/3 of block weights, matching Llama's FFN parameter budget).

![Round 8 2x2 Length-Extrapolation Isolation](results/r8_length_isolation.png)

## Headline Results (WikiText-103 BPE, 12.288M Sampled Tokens, Single Seed)

### 1. Matched `SU(2)` Spinor vs. Llama-Style Comparisons (20.5M Neural / 28.96M Total w/ 3-Tier Memory)

| Experiment | `SU(2)` Spinor | Llama-Style (Vanilla RoPE) | Llama-Style (+ Same Distance Decay) | Takeaway |
| --- | :---: | :---: | :---: | --- |
| **Pure Neural (`ctx=256`, R4/R6)** | `179.54` ppl | **`162.77` ppl** | — | Llama-style wins clean ID (`-0.098` nats); `SU(2)` beats `S²` (`187.31`) & variable-radius (`198.02`) |
| **With 3-Tier Memory (`ctx=256`, R6)** | `152.89` ppl | **`148.69` ppl** | — | Gap narrows to `0.028` nats (`<0.6%` CE) |
| **2×2 Length Isolation (`T=256`, R8A)** | `155.52` | `154.50` | **`132.43`** | Adding learned distance decay to Llama gives a `-22.1` ppl ID boost |
| **2×2 Length Isolation (`T=2048` fixed targets, R8A)** | **`147.94`** *(no-decay: `263.96`)* | `398.47` *(+158%)* | **`124.30`** | **Learned distance decay drives flat `8×` extrapolation**; without decay, `SU(2)` degrades `+52%` vs Llama `+158%` |
| **Strictly Causal `W4A4` Post-Hoc (R8B)** | **`156.17`** (`+4.19`) | `160.25` (`+9.20`) | **`138.59`** (`+9.21`) | `SU(2)` shows half the `W4A4` PPL penalty; overtakes vanilla-RoPE Llama *(note: post-hoc `W2A4` is worse on `SU(2)`: `414.9` vs `206–263`)* |
| **Strictly Causal `W2A4` QAT vs FP16 Cont (R8B)** | **`156.81`** (**`+7.80` / `+5.2%`**) | `160.91` (`+14.32` / `+9.8%`) | **`142.03`** (`+15.61` / `+12.3%`) | `SU(2)` shows roughly half the `W2A4` QAT PPL penalty vs both Llama variants and overtakes vanilla-RoPE Llama |

*Quantization scope (Exp 8B):* Strictly causal per-token activation scaling (`amax(dim=-1, keepdim=True)`, verified `0.0` prefix/batch leakage) and per-channel ternary/4-bit fake-quantization on the `5.97M` block-linear weights (`20.62%` of total params); embeddings, output head, norms, and memory remain floating-point. Measured input `max/RMS` ratios: `qkv`/`ffn_in` are `2.00` for `SU(2)` vs `4.70–5.15` for Llama-style, while `proj` (`8.28` vs `9.01–9.38`) and SwiGLU intermediates (`39.31` vs `34.83–35.75`) remain unconstrained in both. Because Round 8B compares full architectures, it does not isolate quaternion geometry as the sole cause.

![Round 8 Strictly Causal Quantization](results/r8_causal_quant.png)

### 2. Earlier 3D Spin (`S²`) Exploratory Ablations (TinyShakespeare / Synthetic, Single Seed)

- **16-Layer MLP-Free Precession (Round 2B):** Underdamped precession ($|\gamma|/\lambda \approx 1.4$) raised minimum effective rank from `48.1` to `63.4` (`+32%`) and improved validation loss (`2.038 → 1.980`) vs. zero-precession ($\gamma=0$) `S²` LLG.
- **Softmax-Free 16-Pair Associative Recall (Round 3A):** Fixed quartic (`p=4`) `S²` LLG reached `100.0%` accuracy across 16 key-value pairs where bilinear (`p=1`) stayed near the `~8.3%` chance floor. *(Note: did not replicate under Round 4A's changed init/no-warmup setup, where both Llama and LLG stayed at `~8%`.)*
- **Noisy-QAT Self-Adaptation (Rounds 4B & 5C):** Training `S²` and variable-radius models with simulated Gaussian field noise (`σ=0.20`) and ternary weights improved robustness to the same injected noise (`424.6 → 330.1` and `671.9 → 386.5` ppl).

## Fused Triton Kernels (`llg_spinor/triton_su2.py`)

- **`triton_su2_quartic_attn`**: Tiled causal power-law spinor attention with online `log2` row-max shifting (eliminating FP16 underflow even at `sim=0.1, p=8`), IEEE FP32 precision option, $O(T)$ HBM memory, and zero-atomic dQ/dK/dV writes (atomic reductions on per-head rate/power gradients).
- **`triton_su2_spinor_step`**: Single-pass register-fused unit-quaternion left rotation + common $U(1)$ phase rotation + $\mathbb{S}^3$ normalized tangent retraction + recomputing backward.
- **`fast_episodic_copy_add`**: Duplicate-aggregating scatter-add avoiding the dense `(B, T, V)` FP32 copy distribution (`O(B T²)` auxiliary memory, `O(B T³)` bmm compute).
- **Controlled T4 Benchmark (`experiments/bench_triton_su2.py`, verified against the released underflow-safe kernels):**
  - Pure `SU(2)` synthetic training step: `446.3 → 369.1 ms/step` (**`1.21×`**, `18.4k → 22.2k tok/s`), peak VRAM `7,462 → 5,257 MB` (`-30%`).
  - `SU(2) + 3-Tier` synthetic training step: `663.0 → 400.9 ms/step` (**`1.65×`**, `12.4k → 20.4k tok/s`), peak VRAM `11,807 → 5,494 MB` (**`-53%`**) — vs. Llama-style + Fast 3-Tier at `39.2k tok/s` (`5,442 MB`).
  - `T = 2048` attention fwd+bwd: **`81×` less VRAM** (`93.3 MB` vs `7,594 MB` unfused; `27%` below PyTorch SDPA's `128 MB`) with fast forward (`22.0ms`), while underflow-safe backward makes total isolated fwd+bwd latency (`351ms`) slower than unfused (`250ms`) and PyTorch SDPA (`9.40ms`) on T4.

![Triton Benchmark](results/triton_bench.png)

## Repository Layout

```text
llg-spinor-lm/
├── llg_spinor/
│   ├── __init__.py
│   └── triton_su2.py                 # Fused Triton kernels + PyTorch references
├── experiments/
│   ├── bench_triton_su2.py           # Exactness + T=256..2048 speed/VRAM benchmark
│   ├── r2_common.py                  # Shared utilities for Rounds 2 & 3
│   ├── r2a_spintronic.py             # Round 2A: Softmax-free & noisy QAT ablations
│   ├── r2b_deep_precession.py        # Round 2B: 16L MLP-free precession vs rank collapse
│   ├── r2c_anisotropy.py             # Round 2C: Token-local spin fields
│   ├── r3a_recall.py                 # Round 3A: 16-pair Associative Recall (p=4)
│   ├── r3b_unified_lm.py             # Round 3B: TinyShakespeare LM comparison
│   ├── r4_modern_showdown.py         # Round 4: 20.5M WikiText-103 BPE vs Llama-style
│   ├── r5_llb_larmor.py              # Round 5: Rotary encoding + strict S² vs variable-r
│   ├── r6_su2_3tier.py               # Round 6: Complex SU(2) + 3-Tier Memory + control
│   ├── r7_showdowns.py               # Round 7 (superseded by Round 8; see REPORT.md)
│   ├── r8_controlled_ablation.py     # Round 8: 2x2 length isolation + causal W2A4 QAT
│   └── llg_transformer_experiments.ipynb  # Round 1 Colab notebook (incl. gpt2-small probe)
├── results/                          # Clean charts (.png) and raw metrics (.json)
└── docs/
    ├── REPORT.md                     # Full 8-round technical report with all caveats
    └── POST.md                       # Narrative write-up
```

## Quick Start (Requires NVIDIA CUDA GPU + Triton for Kernel Benchmarks)

```bash
pip install "torch>=2.4" "triton>=3.0" tiktoken datasets matplotlib numpy

# 1. Verify Triton kernels (exactness) and run T=256..2048 benchmarks
PYTHONPATH=. python experiments/bench_triton_su2.py

# 2. Run Round 8 (CUDA gate + 2x2 length isolation + strictly causal W2A4 QAT)
PYTHONPATH=. python experiments/r8_controlled_ablation.py
```

## Read More
- Full technical report: [docs/REPORT.md](docs/REPORT.md)
- Narrative write-up: [docs/POST.md](docs/POST.md)
