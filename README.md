# `llg-spinor-lm`: Landau–Lifshitz–Gilbert & Complex $SU(2)$ Spinor Language Models

Empirical GPU study (7 rounds on Tesla T4, ~8.7 Colab compute units total) + **fused Triton kernels** testing whether continuous-time micromagnetics (**Landau–Lifshitz–Gilbert** / **Complex $SU(2)$ spinor dynamics**) can replace softmax and Euclidean MLPs in language models—benchmarked honestly against a modern **RoPE + SwiGLU + FlashAttention Llama** baseline with fair controls.

![Round 7 Triple Showdown](results/r7_showdowns.png)

## Headline Findings (20.5M-Param 50k-Vocab WikiText-103 BPE)

| Regime | Complex `SU(2)` Spinor (Zero Softmax / Zero MLP) | Modern Llama (`RoPE + SwiGLU`) | Verdict |
| --- | :---: | :---: | --- |
| **Pure Neural (`ctx=256`, 20.5M)** | `179.5` ppl (`S_act = 2.00`) | **`162.8` ppl** | Llama wins clean ID (`-0.098` nats); `SU(2)` beats `S²` (`187.3`) & Bloch-ball LLB (`198.0`) |
| **With Identical 3-Tier Memory (`ctx=256`)** | `152.9` ppl (`S_act = 2.00`) | **`148.7` ppl** (`S_act = 8.38`) | Within `0.028` nats (`<0.6%` relative loss); `SU(2)` gains ~2× more from 3-Tier |
| **Zero-Shot 8× Length Extrapolation (`T=2048`)** | **`139.9` tail ppl** *(improves!)* | `306.1` tail ppl *(+117%)* | **`SU(2) + 3-Tier` wins by `2.19×`** (zero YaRN / zero fine-tuning) |
| **Extreme `W2A4` QAT (2-bit W, 4-bit A, 250 steps)** | **`166.3` ppl** (`+13.1` vs FP16) | `175.2` ppl (`+26.9` vs FP16) | **`SU(2) + 3-Tier` overtakes Llama by `-8.9` ppl** |
| **16-Pair Associative Recall (Zero Softmax)** | **`100.0%`** (`p=4`, `99.8%` noisy) | `~8%` (`p=1` bilinear) | Quartic polynomial sharpening ($p \approx 4$) solves recall without softmax |
| **16-Layer Deep Rank Stability (MLP-free)** | **`+32%` min eff. rank** (`63.4` vs `48.1`) | Overdamped ($\gamma=0$) collapses | Underdamped Larmor precession resists rank collapse |
| **Weight-Tied Depth Unrolling (`K = 6 → 48`)** | **Lyapunov $\lambda_L = -0.415$** *(flat)* | $\lambda_L = 0.000$ *(drifts)* | Exact fixed-point contraction on $\mathbb{S}^3$ |

## Fused Triton Kernels (`llg_spinor/triton_su2.py`)

Because quartic spinor attention scores $s_{ij} = \left(\frac{1 + \langle q_i, k_j\rangle}{2}\right)^{p_h} e^{-r_h (i-j)} \in [0, 1]$ are inherently bounded, **Flash-style tiled Triton quartic attention needs zero online softmax max-rescaling**.

- `triton_su2_quartic_attn`: Tiled causal forward + deterministic zero-atomic dKV/dQ backward using hardware SFU `log2`/`exp2` and Tensor Core `tl.dot`. **`2.28×` faster and `81×` less VRAM (`93 MB` vs `7.6 GB`) at `T = 2048`**, even 27% less VRAM than PyTorch SDPA (`128 MB`).
- `triton_su2_spinor_step`: Single-pass register-fused `SU(2)` Cayley rotor + $U(1)$ Hopf phase + $\mathbb{S}^3$ tangent retraction + recomputing backward.
- `fast_episodic_copy_add`: Bit-exact (`max_diff = 0.00`) zero-vocab-allocation sparse scatter-add for Episodic Copy Radar.
- **Real training impact (`6B` 1500 steps on T4):** **`3.49×` faster wall clock** (`457s` vs `1,597s`, identical `153.0` ppl) and **`53%` less peak VRAM** (`11.8 GB → 5.5 GB`).

![Triton Benchmark](results/triton_bench.png)

## Repository Layout

```text
llg-spinor-lm/
├── llg_spinor/
│   ├── __init__.py
│   └── triton_su2.py          # Fused Triton kernels + PyTorch references
├── experiments/
│   ├── bench_triton_su2.py    # Exactness (1e-6) + T=256..2048 speed/VRAM benchmark
│   ├── r2a_spintronic.py      # Round 2A: Killing softmax + 2-bit/noise QAT
│   ├── r2b_deep_precession.py # Round 2B: 16L precession vs rank collapse
│   ├── r2c_anisotropy.py      # Round 2C: Replacing MLPs inside LLG
│   ├── r3a_recall.py          # Round 3A: 16-pair Associative Recall (p=4)
│   ├── r3b_unified_lm.py      # Round 3B: Unified TinyShakespeare LM showdown
│   ├── r4_modern_showdown.py  # Round 4: 20.5M WikiText-103 BPE vs Modern Llama
│   ├── r5_llb_larmor.py       # Round 5: 3D Larmor-RoPE + Strict S² vs Bloch-Ball LLB
│   ├── r6_su2_3tier.py        # Round 6: Complex SU(2) + 3-Tier Memory + Fair Control
│   ├── r7_showdowns.py        # Round 7: W2A4 QAT + 8x Length Extrap + Looped Depth
│   └── llg_transformer_experiments.ipynb  # Round 1 Colab notebook (incl. gpt2-small probe)
├── results/                   # All plots (.png) and raw metrics (.json)
└── docs/
    ├── REPORT.md              # Full 7-round technical report with all tables & caveats
    └── POST.md                # Long-form blog / Substack write-up
```

## Quick Start

```bash
pip install torch triton tiktoken datasets matplotlib numpy

# 1. Verify Triton kernels (fwd+bwd exactness) and run T=256..2048 benchmarks
PYTHONPATH=. python experiments/bench_triton_su2.py

# 2. Reproduce Round 7 (W2A4 QAT + 8x Length Extrapolation + Looped Depth, ~19 min on T4)
PYTHONPATH=. python experiments/r7_showdowns.py
```

## Read More
- Full technical report: [docs/REPORT.md](docs/REPORT.md)
- Narrative write-up: [docs/POST.md](docs/POST.md)
