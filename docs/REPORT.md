# Testing `LLG <=> Transformer*` on Real GPUs

**Origin:** Investigating [`@cirnosad`'s Dec 24, 2026 post](https://x.com/cirnosad/status/2135959654081655033) (*"I'll write up a formal proof of LLG <=> Transformer\* soon"*). In an idealized continuous-time model with unit-normalized 3D spins, tangent-projected attention shares its mathematical form with the damping component of **Landau–Lifshitz–Gilbert (LLG)** dynamics (related literature: Geshkovski et al., *A mathematical perspective on Transformers*; Bhattacharjee & Lee, *Phys. Rev. E* / [arXiv:2507.00683](https://arxiv.org/abs/2507.00683), which studies a spin-bath Hamiltonian interpretation of attention). We used that correspondence as an architectural design principle across 8 rounds of empirical GPU experiments.

**Hardware:** All GPU runs executed via `google-colab-cli` on **Tesla T4 GPUs (15.6 GB VRAM)** (PyTorch `2.14.1+cu130`, Triton `3.8.0`, CUDA `13.0` in Rounds 7–8). Single-seed runs throughout; raw JSONs are committed for Rounds 4–8 and the Triton benchmark.

---

## 1. Exact Norm-Preserving 3D LLG Integrator

Each token embedding of width $d = 192$ is factored into $S = d/3 = 64$ unit 3D spins $\mathbf{m}_{i,s} \in \mathbb{S}^2$ ($\|\mathbf{m}_{i,s}\| = 1$), evolved under:

$$\frac{d\mathbf{m}}{dt} = -\gamma (\mathbf{m} \times \mathbf{H}_{\text{eff}}) - \lambda\,\mathbf{m} \times (\mathbf{m} \times \mathbf{H}_{\text{eff}}) = \boldsymbol{\Omega} \times \mathbf{m}, \qquad \boldsymbol{\Omega} = \gamma\,\mathbf{H}_{\text{eff}} + \lambda\,(\mathbf{m} \times \mathbf{H}_{\text{eff}})$$

- **Damping ($\lambda > 0$):** $-\mathbf{m}\times(\mathbf{m}\times\mathbf{H}_{\text{eff}}) = \mathbf{H}_{\text{eff}} - (\mathbf{m}\cdot\mathbf{H}_{\text{eff}})\mathbf{m} = \mathbf{P}_{\mathbf{m}}(\mathbf{H}_{\text{eff}})$ — identical to tangent-space attention projection on the unit sphere.
- **Precession ($\gamma$):** $-\gamma(\mathbf{m}\times\mathbf{H}_{\text{eff}})$ — energy-conserving orthogonal rotation around $\mathbf{H}_{\text{eff}}$.
- **Integrator:** 2nd-order midpoint **Cayley transform** in `float32`:
  $$\mathbf{m}_{\text{new}} = \frac{(1 - \|\mathbf{v}\|^2)\mathbf{m} + 2(\mathbf{v}\cdot\mathbf{m})\mathbf{v} + 2(\mathbf{v}\times\mathbf{m})}{1 + \|\mathbf{v}\|^2}, \qquad \mathbf{v} = \frac{\Delta t}{2}\boldsymbol{\Omega}$$
  Preserves $\|\mathbf{m}\| = 1$ to `8.34e-7` over 40 steps with zero trigonometric singularities and clean PyTorch autograd.

---

## 2. Round 1 — Core Feasibility, Autonomous Ablation & GPT-2 Probe

Notebook: [`experiments/llg_transformer_experiments.ipynb`](../experiments/llg_transformer_experiments.ipynb).

### Exp 1: 3D-Spin LLG-Transformer vs. Baseline + Spintronic Stress Test
*TinyShakespeare (char-level, vocab=65, `block_size=128`, `d_model=192`, 6 layers, 4 heads, 2.71M params, 600 steps).*

| Model | Val Loss | Key Observation |
| --- | :---: | --- |
| `Baseline (Standard Transformer)` | **1.855** | Fastest wall-clock (55.5s) |
| `LLG-Full (Precession + Damping)` | **1.921** | Learned $|\gamma| \approx 0.24\text{--}0.31$, $\lambda \approx 1.04$; less rank collapse in L1–L4 |
| `LLG-Overdamped (gamma = 0)` | **1.926** | Higher pairwise cosine sim & lower effective rank in L1–L4 |

**Hardware stress test on `LLG-Full` (mean $\|\mathbf{H}_{\text{eff}}\| = 0.856$, no retraining):**
- **4-bit quantized couplings:** `1.925` vs `1.915` FP32 — virtually lossless across the entire noise sweep.
- **Simulated Gaussian field noise (sLLG):** Up to $\sigma = 0.10$ (scaled by $1/\sqrt{\Delta t}$ per component, giving RMS 3D noise norm $\approx 0.245$, or ~29% of the `0.856` field scale), loss barely moved (`1.915 → 1.942`). Breaks down above $\sigma \approx 0.50$ (`2.492 → 3.555`) or at naive post-hoc 2-bit/1-bit (`2.874` / `2.739`).

![Experiment 1 curves](../results/exp1_curves.png)
![Experiment 1 hardware stress test](../results/exp1_hardware.png)

### Exp 2: The `*` Reality Check (Weight-Tied Autonomous Law & No MLPs)
*8 layers/steps, `d_model=192`, 600 steps.*

| Model | Params | Val Loss | Inference Unroll (steps `1 → 8 → 10 → 16`) |
| --- | :---: | :---: | --- |
| `1. Untied LLG + MLP` | 3.60M | **1.914** | — |
| `2. Weight-Tied LLG + MLP` | 0.49M | **2.104** | `3.014 → 2.112 → 2.152 → 2.967` (sharp V-minimum) |
| `3. Untied LLG (No MLP)` | 1.23M | **2.267** | — |
| `4. Pure Autonomous LLG (Tied, No MLP)` | 0.20M | **2.410** | `3.007 → 2.412 → 2.409 → 2.716` (flat attractor basin!) |

- Removing MLPs (`+0.353` nats) hurts almost twice as much as tying weights into one autonomous physical law (`+0.190` nats).
- Pure autonomous LLG stays compact on $(\mathbb{S}^2)^{64}$, forming a flat attractor that slightly *improves* at 10 steps (`2.409` vs `2.412` at trained depth 8).

![Experiment 2 ablations](../results/exp2_ablations.png)

### Exp 3: Probing Real Pretrained `gpt2-small` (124M, 4 Short Prompts)
- **Spherical rotation per layer:** All-layer average **15.0° (Attention)** vs **13.8° (MLP)** — across most middle layers (**Layers 1–10**), MLPs produced larger angular displacements (~12–16°) than Attention (~6–10°).
- **Tangential norm fraction:** Attention averaged **0.935** across layers (note: in 768 dimensions, even a random isotropic direction has expected squared tangential fraction $767/768$, so this observation alone does not establish a magnetic mechanism—rather, the large MLP rotations motivated including nonlinear token-local fields in our later models).

![Experiment 3 GPT-2 probe](../results/exp3_gpt2.png)

---

## 3. Round 2 — True Spintronic Physics & Deep Precession

Scripts: [`experiments/r2_common.py`](../experiments/r2_common.py), [`experiments/r2a_spintronic.py`](../experiments/r2a_spintronic.py), [`experiments/r2b_deep_precession.py`](../experiments/r2b_deep_precession.py), [`experiments/r2c_anisotropy.py`](../experiments/r2c_anisotropy.py).

### Exp 2A: Killing Softmax + Noise-Aware sLLG & 1/2-Bit QAT
*6 layers, `d_model=192`, 600 steps.*

| Coupling / Hardware Co-Design | Val Loss (Clean) | Val Loss ($\sigma = 0.25$) | Val Loss ($\sigma = 0.50$) |
| --- | :---: | :---: | :---: |
| `Softmax-LLG (FP32, clean-trained)` | `1.947` | `2.137` | `2.650` |
| `Softmax-LLG (FP32 → post-hoc 2-bit)` | `3.428` | `3.512` | `3.695` |
| `Local-Exchange-LLG (FP32, NO QK routing)` | `1.766` | — | — |
| `Bilinear-Decay-LLG (FP32, NO softmax)` | **`1.644`** | — | — |
| `Noise+2bit QAT Softmax-LLG` | `1.966` | `2.009` | `2.151` |
| `Noise+1bit QAT Softmax-LLG (binary!)` | `2.162` | `2.187` | `2.292` |
| `Noise+2bit QAT Bilinear-LLG (NO softmax)` | **`1.698`** | **`1.729`** | **`1.859`** |

- Multi-scale exponential decay + bilinear dot-product (`(1 + q·k)`) beat both Softmax-LLG (`1.947` clean eval) and the Exp 1 Standard Transformer (`1.855`).
- Training with STE 2-bit/1-bit weights + simulated Gaussian field noise eliminated post-hoc collapse and beat clean-trained FP32 under the same injected noise class.

![Round 2A spintronic coupling & QAT](../results/r2a_spintronic.png)

### Exp 2B: Precession Without MLPs (Deep 16-Layer Pure LLG)
*16 layers, **zero MLPs**, `d_model=192`, 2.41M params, 700 steps.*

| 16-Layer Pure LLG Variant | Val Loss | Final Cosine Sim | Min Eff. Rank | Final Eff. Rank |
| --- | :---: | :---: | :---: | :---: |
| `Overdamped (gamma = 0)` | `2.038` | `0.217` | `48.1` | `72.2` |
| `Learnable Weak Precession (|γ|/λ ≈ 0.24)` | `2.025` | `0.180` | `50.3` | `73.4` |
| `Strong Precession (|γ|/λ ≈ 1.40)` | **`1.980`** | **`0.157`** | **`63.4` (+32%)** | **`82.6`** |

- Without MLPs masking the dynamics, **underdamped LLG precession won monotonically on loss, collapse resistance, and effective rank**—and the optimizer grew $|\gamma|/\lambda$ monotonically with depth (`1.34 → 1.48`).

![Round 2B deep 16L precession](../results/r2b_deep_precession.png)

### Exp 2C: Replacing MLPs with Physical Magnetic Anisotropy Inside `llg_step`
*6 layers, `d_model=192`, 600 steps.*

| Intra-Token Field Variant | Params | Val Loss | MLP Gap Closed |
| --- | :---: | :---: | :---: |
| `Pure LLG (Attn field only)` | 0.94M | `2.291` | 0% |
| `+ Per-Spin Crystal Anisotropy (uniaxial + cubic)` | 0.94M | `2.274` | 4% |
| `+ Conservative Multi-Spin Energy Field (-dE/dm)` | 1.83M | `2.233` | 15% |
| `+ General Asymmetric Spin Field (All-LLG)` | 2.71M | **`2.053`** | **61%** |
| `+ Standard Euclidean Residual MLP (ref)` | 2.71M | `1.900` | 100% |

- Strictly symmetric/conservative spin Hamiltonians ($-\nabla E$) only close 15% of the MLP gap; asymmetric spin-torque fields inside `llg_step` close **61%** while staying strictly on $(\mathbb{S}^2)^{64}$.

![Round 2C physical anisotropy vs MLP](../results/r2c_anisotropy.png)

---

## 4. Round 3 — Long-Range Needle-in-a-Haystack & Unified Spintronic LM

Scripts: [`experiments/r3a_recall.py`](../experiments/r3a_recall.py), [`experiments/r3b_unified_lm.py`](../experiments/r3b_unified_lm.py) (with Kaiming init fix in `QuantLinear`).

### Exp 3A: Multi-Query Associative Recall (16 KV Pairs, 8 Queries, 2 Layers, 1200 Steps)
*Unique keys & unique values (bag-of-values exclusion baseline over 8 distinct queries = `8.29%`; first-query chance = `6.25%`; measured query-to-value distances `2..46`).*

| Model | Clean Overall | Near (1–16) | Mid (17–32) | Far (33–48) | Thermal $\sigma=0.20$ |
| --- | :---: | :---: | :---: | :---: | :---: |
| `1. Standard Transformer (Softmax+MLP)` | `8.2%` | `7.1%` | `8.4%` | `8.7%` | `8.3%` |
| `2. All-LLG Softmax (No MLP, Strong γ)` | `8.1%` | `7.2%` | `8.6%` | `9.0%` | `8.2%` |
| `3. Local-Exchange-LLG (No QK)` | `8.4%` | `9.1%` | `8.0%` | `9.5%` | `8.2%` |
| `4. Bilinear-Decay-LLG (p=1, No Softmax)` | `8.3%` | `7.7%` | `8.6%` | `9.0%` | `8.2%` |
| `5. Quartic-Spin-LLG (p=4, No Softmax)` | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`99.8%` (Far: `99.7%`)** |
| `6. Full Spintronic (p=4, 2-bit+Noisy from step 0)` | `8.5%` | `7.5%` | `8.8%` | `8.4%` | `8.6%` |

- **`Quartic-Spin-LLG` ($p=4$, `((1 + q·k)/2)^4` × learned magnon decay, no softmax, no additive FFN residual — uses a 2-layer tanh local field)** was the *only* architecture to solve 16-pair long-range recall within 1200 steps.
- Harsh 2-bit noise *from step 0* blocked the sharp grokking transition (whereas clean-trained `Quartic-Spin-LLG` held `99.8%` under $\sigma=0.20$ injected field noise).

![Round 3A associative recall](../results/r3a_recall.png)

### Exp 3B: Unified Spintronic LM Showdown on TinyShakespeare (1000 Steps, 2.71M Params)

| Model | Softmax? | Additive FFN? | Weights | Clean Val (PPL) | Injected Noise $\sigma=0.25$ (PPL) |
| --- | :---: | :---: | :---: | :---: | :---: |
| `1. Standard Transformer` | Yes | Yes | FP32 | `1.654` (`5.23`) | *n/a (digital)* |
| `2. Bilinear-LLG + MLP` | **No** | Yes | FP32 | **`1.535`** (`4.64`) | `1.943` (`6.98`) |
| `3. Full Spintronic (p=1, All-LLG)` | **No** | **No** | FP32 | `1.605` (`4.98`) | `2.363` (`10.63`) |
| `4. Full Spintronic (p=4, All-LLG)` | **No** | **No** | FP32 | **`1.596`** (`4.93`) | `2.317` (`10.14`) |
| `5. Full Spintronic (p=4, All-LLG, 2-bit+Noisy)` | **No** | **No** | **2-bit** | `1.736` (`5.67`) | **`1.833`** (`6.25`) |

![Round 3B unified LM](../results/r3b_unified_lm.png)

---

## 5. Round 4 — Make-or-Break Modern Showdown (20.5M Params, Real BPE WikiText-103)

Script: [`experiments/r4_modern_showdown.py`](../experiments/r4_modern_showdown.py) ([`r4_results.json`](../results/r4_results.json); ran on T4 GPU).

### Exp 4B: WikiText-103 Subword BPE (`vocab=50,257`, `ctx=256`, 12.288M sampled tokens, 1500 steps, ~20.5M params)

| Model | Softmax? | Additive FFN? | Weights | Clean Val Loss (PPL) | Injected Noise $\sigma=0.25$ Val Loss (PPL) | T4 Throughput |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1. Modern Llama (RoPE + SwiGLU + RMSNorm)` | Yes | Yes | FP32 | **`5.092` (`162.8`)** | *n/a (digital)* | `12.0k tok/s` |
| `2. Quartic-LLG (p=4) + SwiGLU` | **No** | Yes | FP32 | **`5.212` (`183.4`)** | `5.543` (`255.5`) | `10.2k tok/s` |
| `3. Full Spintronic Quartic-LLG (All-LLG)` | **No** | **No** | FP32 | `5.413` (`224.2`) | `6.051` (`424.6`) | `9.5k tok/s` |
| `4. Full Spintronic → 2-bit + Noisy sLLG (QAT@1200)` | **No** | **No** | **2-bit** | `5.524` (`250.6`) | **`5.799` (`330.1`)** | `9.5k tok/s` |

* **Key Reality Check:** Against a **modern Llama baseline (`RoPE + SwiGLU + RMSNorm`)** on real 50k-vocab subword BPE text, modern Llama **wins cleanly in-distribution** (`162.8` vs `183.4` hybrid vs `224.2` pure All-LLG). Our Round 3B win (`1.596` vs `1.654`) on char-level TinyShakespeare was largely a consequence of benchmarking against 2019-style absolute positional embeddings + GELU on a short char dataset.
* **What still held up impressively at 20.5M BPE scale:**
  * Killing softmax (`Quartic-LLG + SwiGLU`) only cost **`+0.120` nats** (`183.4` vs `162.8` ppl) at **85% of Llama's T4 throughput** (`10.2k` vs `12.0k tok/s`).
  * Removing SwiGLU too (`All-LLG`) cost another `+0.201` nats (`224.2` ppl)—matching our Round 1/2/3 conclusion that Euclidean SwiGLU/MLP mixing carries real capacity.
  * Just 300 steps of late-stage **2-bit STE + $\sigma=0.20$ thermal noise adaptation** cut noisy ($\sigma=0.25$) perplexity from `424.6` down to **`330.1`** (`-94.5` ppl!) while keeping 100% unit 3D spins and 2-bit weights everywhere.
* *(Note on Exp 4A: both RoPE Llama and Quartic-LLG stayed pre-grokking at ~8% in 1200 steps on 4A because `r4_modern_showdown.py` used `std=0.02` embedding init with no warmup, unlike Round 3A's `std=1.0` + warmup.)*

![Round 4B WikiText-103 BPE showdown](../results/r4b_bpe_showdown.png)

---

## 6. Round 5 — Rotary Spin Encoding + SwiGLU Local Field + Variable-Radius (`S²` vs Bloch-Ball Inspired, WikiText-103 BPE)

Script: [`experiments/r5_llb_larmor.py`](../experiments/r5_llb_larmor.py) ([`r5_results.json`](../results/r5_results.json); 12.288M sampled training tokens from the first ~15M WikiText-103 tokens; T4 GPU).

*Architecture note (Rounds 5–8):* Starting in Round 5, the spinor blocks use a full-sized SwiGLU network (`3.98M` weights across 6 layers) to generate the token-local spinor field driving the manifold-constrained update—so there is **no additive Euclidean FFN residual**, rather than zero feed-forward parameters. Likewise, `5B`/`5C` implement a learned sigmoid longitudinal relaxation inspired by LLB rather than an established physical LLB integrator.

| Model (~20.45M–20.53M params, WikiText-103 BPE) | Softmax? | Additive FFN? | State Constraint | Clean Val (PPL) | Noisy $\sigma=0.25$ (PPL) | Block-Out `S_act` | Mean Radius |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `R4 Llama-style (RoPE + SwiGLU, 20.45M)` *(ref)* | Yes | Yes | $\mathbb{R}^d$ | **`5.092` (`162.77`)** | *n/a* | — | — |
| `R4 Quartic-LLG + SwiGLU (20.52M)` *(ref)* | **No** | Yes | $\mathbb{S}^2 + \mathbb{R}^d$ | `5.212` (`183.43`) | `5.543` (`255.49`) | — | — |
| `R4 All-LLG (tanh field, no RoPE, 20.53M)` *(ref)* | **No** | **No** | $\mathbb{S}^2$ | `5.413` (`224.22`) | `6.051` (`424.56`) | — | `1.000` |
| **`5A. Strict S² + 3D Rotary + SwiGLU Field (20.45M)`** | **No** | **No** | **Strict $\mathbb{S}^2$** | **`5.233` (`187.31`)** | `6.452` (`633.70`) | **`1.73`** | **`1.000`** |
| `5B. Variable-Radius (Bloch-ball inspired, 20.45M)` | **No** | **No** | $0 \le r \le 1$ | `5.288` (`198.02`) | `6.510` (`671.85`) | `2.02` | `0.756` |
| `5C. Variable-Radius → 2-bit + Noisy QAT@1200 (20.45M)` | **No** | **No** | $0 \le r \le 1$, **2-bit** | `5.488` (`241.85`) | **`5.957` (`386.49`)** | `2.02` | `0.791` |

* **Strict $\mathbb{S}^2$ `5A` dropped `-36.9` ppl vs. Round 4B's `All-LLG` (`224.22 → 187.31` ppl)** (multiple changes combined: 3D rotary encoding, learnable power-law exponents, and SwiGLU local field).
* **Strict unit-sphere (`187.31`) outperformed variable-radius (`198.02`) by `-10.7` ppl**, and under simulated field noise + 2-bit QAT (`5C`), mean radius moved back upward (`0.756 → 0.791`).
* **Learnable power-law exponents:** Initialized at `[1.5, 2.5, 3.5, 4.5, 6.0, 8.0]` (mean `4.333`); post-training layer means remained close to initialization at `4.24–4.40`.

![Round 5 S² vs Variable-Radius comparison](../results/r5_llb_showdown.png)

---

## 7. Round 6 — Unit-Quaternion (`SU(2)`) Spinors + 3-Tier Memory & Fair Control (WikiText-103 BPE)

Script: [`experiments/r6_su2_3tier.py`](../experiments/r6_su2_3tier.py) ([`r6_results.json`](../results/r6_results.json); 12.288M sampled training tokens; T4 GPU).

We parameterized token states as products of unit quaternions ($\mathbb{S}^3 \cong SU(2)$, norm $\|q\|_2 = 1$), evolving each block via left quaternion multiplication (`normalize([1, u])`), a common $U(1)$ complex phase rotation, and a normalized tangent retraction driven by real-valued trainable scalars $(\omega, \omega_0, \gamma)$ and a SwiGLU-generated local spinor field. We then paired both `SU(2)` and our Llama-style baseline with the **exact same strictly causal 3-tier memory** (slow EMA bath + 32 MiB causal n-gram hash table + episodic suffix copy):

| Model (WikiText-103 BPE, 1500 steps) | Softmax? | Additive FFN? | Neural / Total Params | Clean Val (PPL) | Noisy $\sigma=0.25$ (PPL) | Block-Out `S_act` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `R4 All-LLG (S², tanh field)` *(ref)* | **No** | **No** | `20.53M / 20.53M` | `5.413` (`224.22`) | `6.051` (`424.56`) | — |
| `R5A Strict S² + 3D Rotary + SwiGLU Field` *(ref)* | **No** | **No** | `20.45M / 20.45M` | `5.233` (`187.31`) | `6.452` (`633.70`) | `1.73` |
| `R4 Llama-style (RoPE + SwiGLU)` *(ref)* | Yes | Yes | `20.45M / 20.45M` | `5.092` (`162.77`) | *n/a* | — |
| **`6A. Pure Unit-Quaternion SU(2)`** | **No** | **No** | `20.45M / 20.45M` | **`5.190` (`179.54`)** | `6.219` (`502.01`) | **`2.00`** |
| **`6B. Unit-Quaternion SU(2) + 3-Tier Memory`** | **No** | **No** | `20.57M / 28.96M` | **`5.030` (`152.89`)** | `6.078` (`436.34`) | **`2.00`** |
| **`6C. Llama-style + Same 3-Tier Memory (Control)`** | Yes | Yes | `20.57M / 28.96M` | **`5.002` (`148.69`)** | *n/a* | `8.38` |

* **Unit-quaternion `SU(2)` (`179.54`) beat `S²` (`187.31`) by `-7.8` ppl** at matched `20.45M` parameters (note `S² ≃ SO(3)/SO(2)` vs $\mathbb{S}^3 \cong SU(2)$; several parameterization choices changed together).
* **Fair control (`6C`):** Adding the same 3-tier memory helped both models (`-26.65` ppl for `SU(2)` and `-14.08` ppl for Llama-style across separate rounds), narrowing the clean `ctx=256` gap to **`0.0278` nats (`4.20` ppl, `2.82%` relative PPL / `<0.6%` relative CE)**.
* **Outlier metric qualification:** `S_act = 2.00` vs `8.38` measures the mean block-output `max/RMS` ratio on one validation batch (unit quaternions satisfy `max/RMS ≤ 2.0` algebraically); intermediate SwiGLU activations remain unconstrained in both models (measured directly in Round 8B below).

![Rounds 4 to 6 Progression](../results/r6_su2_3tier.png)

---

## 8. Fused Triton Kernels (`llg_spinor/triton_su2.py`)

We implemented three autograd-compatible GPU primitives in [`llg_spinor/triton_su2.py`](../llg_spinor/triton_su2.py) and benchmarked them under matched synthetic training steps on Tesla T4 ([`experiments/bench_triton_su2.py`](../experiments/bench_triton_su2.py), [`triton_bench.json`](../results/triton_bench.json)):

1. **`triton_su2_quartic_attn`** — Tiled causal power-law spinor attention with online `log2` row-max shifting (eliminating FP16 underflow even at adversarial `q·k = -0.8, p = 8`, verified in Round 8's CUDA gate to `0.00` diff at `T=1` and `2.44e-4` = 1 FP16 ULP at `T=64`), IEEE precision option for FP32 dots, $O(T)$ HBM memory, and zero-atomic dQ/dK/dV writes (atomic reductions on per-head `drates`/`dpowers`).
2. **`triton_su2_spinor_step`** — Single-pass register-fused unit-quaternion left rotation + common $U(1)$ phase rotation + $\mathbb{S}^3$ normalized tangent retraction + recomputing backward.
3. **`fast_episodic_copy_add`** — Duplicate-aggregating scatter-add avoiding the dense `(B, T, 50257)` FP32 copy distribution (`O(BT²)` auxiliary memory, `O(BT³)` bmm compute).

* **Verification (released kernels, `experiments/bench_triton_su2.py`):** FP32 IEEE max fwd diff `5e-6`, `dq 2.3e-5`, `dk 1.8e-5`, `dv 4e-6`; irregular `T = 1..513` FP32 fwd+bwd max diff `fwd 5e-6`, `dq 3.6e-5`, `dk 2.8e-5`, `dv 5e-6`; adversarial FP16 underflow (`q·k = -0.8, p = 8.0`) `fwd_diff = 0.0` at `T=1` and `2.44e-4` (1 FP16 ULP) at `T=64`, `dv_diff = 0.0`; random FP16 max attention grad diff `0.015625`.
* **Controlled synthetic training-step benchmark (`B=32, T=256`, T4 forced FP16 AMP, released kernels):**
  * **`6A` Pure `SU(2)`:** `446.3 → 369.1 ms/step` (**`1.21×`**, `18.4k → 22.2k tok/s`), peak VRAM `7,462 → 5,257 MB` (`-30%`).
  * **`6B` `SU(2)` + 3-Tier:** `663.0 → 400.9 ms/step` (**`1.65×`**, `12.4k → 20.4k tok/s`), peak VRAM `11,807 → 5,494 MB` (**`-53%`**, matching Llama-style + Fast 3-Tier at `39.2k tok/s`, `5,442 MB`).
  * **`T = 2048` isolated attention fwd+bwd:** **`81×` less VRAM** (`93.3 MB` vs `7,594.4 MB` unfused; `27%` below PyTorch causal SDPA's `128.0 MB`) and fast forward (`22.0ms`), while adding online `log2` row-max underflow safety increased Turing backward register pressure (`350.96ms` vs `250.37ms` unfused, `9.40ms` PyTorch SDPA).

![Fused Triton Benchmark](../results/triton_bench.png)

---

## 9. Round 7 — Preliminary Showdowns & Peer-Review Corrections

Script: [`experiments/r7_showdowns.py`](../experiments/r7_showdowns.py) ([`r7_results.json`](../results/r7_results.json)). Round 7 produced an intriguing `8×` zero-shot length-extrapolation observation (`139.94` vs `306.07` tail-half PPL at `T = 2048`, verified zero leakage), **but adversarial peer review identified three methodological defects that led us to withdraw 7A/7C and replace 7A/7B with controlled Round 8:**

1. **Exp 7A withdrawn (future-token leakage):** The original Round 7A run used global `xf.abs().amax()` across batch and sequence positions, leaking future tokens into prefix logits. *(Fixed in code to strictly causal `amax(dim=-1, keepdim=True)` and rerun cleanly in Round 8B.)*
2. **Exp 7B confounded (distance decay vs. vanilla RoPE):** `SU(2)` had learned per-head exponential distance decay while Llama-style used unextended vanilla RoPE without distance bias, and validation window locations shifted across lengths. *(Resolved cleanly by Round 8A's 2×2 fixed-target isolation below.)*
3. **Exp 7C withdrawn (invalid Lyapunov estimate):** Neither 1-block weight-tied model learned 4-hop pointer chasing (`1.6%` vs `5.1%` accuracy vs `4.17%` uniform guess). While successive `SU(2)` state updates diminished over repeated block applications and loss remained approximately constant (`3.185` from `K=6..48`, vs Llama drifting `3.143 → 3.165`), our earlier log-linear fit on rounded step differences was numerically invalid and is withdrawn.

---

## 10. Round 8 — Controlled 2×2 Length Isolation & Strictly Causal `W2A4` Quantization

Script: [`experiments/r8_controlled_ablation.py`](../experiments/r8_controlled_ablation.py) ([`r8_results.json`](../results/r8_results.json); Tesla T4, PyTorch `2.14.1+cu130`, Triton `3.8.0`, forced FP16 AMP).

Every model in Round 8 trained on the **exact same 1,500 precomputed batches** (`12.288M` sampled tokens from the first ~15M WikiText-103 training tokens, identical Fast 3-Tier Memory, `20.57M` neural / `28.96M` total params). An automated CUDA verification gate passed before training: adversarial FP16 underflow (`ref=0.009979, tri=0.009979`, `0.00` diff at `T=1`, `2.44e-4` at `T=64`), irregular `T = 1..513` (`5.72e-6` FP32 / `1.95e-3` FP16), `T=1` output shape `(1, 1, 50257)`, and GPU `W2A4` prefix+batch invariance (`0.0` diff).

### Exp 8A: 2×2 Length-Extrapolation Isolation (Exact Same 20,480 Target Tokens)

All four `ctx = 256`-trained models were scored zero-shot on the **exact same 80 target spans (`20,480` identical target token predictions)** under prefix lengths `T = 256, 512, 1024, 2048` (eliminating validation window-content confounds):

| 2×2 Controlled Model (paired 1,500 batches) | `T=256` (1×) | `T=512` (2×) | `T=1024` (4×) | `T=2048` (8×) | Full-Window `T=2048` | Change (`256 → 2048`) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M1. SU(2) + Decay + 3T`** | `155.52` | `147.87` | `147.93` | **`147.94`** | `145.53` | **`-4.9%`** (flat 2×→8×) |
| `M2. SU(2) No-Decay + 3T` (`r = 0`) | `173.42` | `217.44` | `245.76` | `263.96` | `234.09` | `+52.2%` |
| **`M3. Llama-style + Decay + 3T`** | **`132.43`** | **`124.29`** | **`124.30`** | **`124.30`** | **`123.12`** | **`-6.1%` (best overall!)** |
| `M4. Llama-style No-Decay (RoPE) + 3T` | `154.50` | `172.86` | `258.66` | `398.47` | `258.24` | `+157.9%` |

* **Key finding 1 — Learned distance decay is the primary driver of flat `8×` extrapolation:** Removing distance decay from `SU(2)` (`M2`) causes `+52.2%` degradation by `T = 2048`. Conversely, adding the exact same learned per-head `-r_h(i - j)` bias to Llama-style (`M3` vs `M4`) not only locks Llama flat from `T = 512` to `2048`, it also improves Llama by **`-22.07` ppl at `T = 256`**, growing to **`-48.57` (`512`), `-134.36` (`1024`), and `-274.17` (`2048`)**—making `M3` (`124.30` vs `M1`'s `147.94`, a `23.1–23.6` ppl lead across all four lengths) our strongest overall model.
* **Key finding 2 — Secondary geometric damping without decay:** Comparing the two no-decay models (`M2` vs `M4`), `SU(2)` degraded ~3× less (`+52.2%` vs `+157.9%`) than vanilla-RoPE Llama at `T = 2048`.

![Round 8 2x2 Length-Extrapolation Isolation](../results/r8_length_isolation.png)

### Exp 8B: Strictly Causal Per-Token Block-Linear Fake Quantization (`20.62%` of Total Params)

Evaluated on 35 fixed deterministic validation batches using strictly causal per-token activation scaling (`amax(dim=-1, keepdim=True)`, verified `0.0` leakage) and per-channel ternary/4-bit fake-quantization on the `5.97M` block-linear weights (`qkv`, `proj`, `ffn_in`, `ffn_swiglu_mid`; embeddings, head, norms, and memory remain floating-point), paired with a **250-step FP16 continuation control** on identical shared batches:

| Model | `FP16` | `W8A8` | `W4A8` | **`W4A4` (Post-Hoc)** | `W2A4` (Post-Hoc) | `FP16` Cont (250st) | **`W2A4` QAT (250st)** | **QAT Cost vs FP16 Cont** |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M1. SU(2) + Decay + 3T`** | `151.98` | `152.00` | `152.65` | **`156.17` (`+4.19`)** | `414.92` | `149.01` | **`156.81`** | **`+7.80` (`+5.2%`)** |
| **`M4. Llama (RoPE) + 3T`** | `151.05` | `151.08` | `152.65` | `160.25` (`+9.20`) | `263.44` | `146.59` | `160.91` | `+14.32` (`+9.8%`) |
| **`M3. Llama + Decay + 3T`** | **`129.38`** | **`129.41`** | **`130.85`** | **`138.59`** (`+9.21`) | **`206.22`** | **`126.42`** | **`142.03`** | `+15.61` (`+12.3%`) |

**Measured actual input `max/RMS` ratios entering each quantized linear layer (mean over 6 layers):**

| Model | `qkv` input | `proj` input | `ffn_in` input | `ffn_swiglu_mid` (`silu(x1)*x2`) |
| --- | :---: | :---: | :---: | :---: |
| **`M1. SU(2) + Decay + 3T`** | **`2.00`** | `8.28` | **`2.00`** | `39.31` |
| `M3. Llama + Decay + 3T` | `4.70` | `9.01` | `4.79` | `35.75` |
| `M4. Llama No-Decay + 3T` | `5.14` | `9.38` | `5.15` | `34.83` |

* **Clean surviving quantization observation (with post-hoc `W2A4` caveat):** Under strictly causal per-token block-linear fake quantization, `SU(2)`'s bounded unit-quaternion inputs (`qkv` & `ffn_in` pinned at `max/RMS = 2.00` vs `4.70–5.15`, while `proj` is `8.28` and `ffn_swiglu_mid` is `39.31`) **showed roughly half the perplexity penalty under both post-hoc `W4A4` (`+4.19` vs `+9.20`/`+9.21` PPL) and paired `W2A4` QAT (`+5.2%` vs `+9.8%`/`+12.3%` relative to FP16 continuation)**. `SU(2)` overtook vanilla-RoPE Llama (`M4`) in both post-hoc `W4A4` (`156.17` vs `160.25`) and `W2A4` QAT (`156.81` vs `160.91`), while `Llama + Decay` (`M3`) retained the lowest absolute `W2A4` perplexity (`142.03`) due to its lower FP16 starting point (`126.42`). Important caveat: *post-hoc* `W2A4` without QAT degraded `SU(2)` substantially worse (`414.92` vs `206.22–263.44`), and because Round 8B compares complete architectures, it does not isolate quaternion geometry as the sole cause of the smaller `W4A4` post-hoc / `W2A4` QAT penalties.

![Round 8 Strictly Causal Quantization](../results/r8_causal_quant.png)

---

## 11. Final Synthesis & Honest Caveats

1. **In-distribution quality & GPU speed:** At `ctx = 256` on digital GPUs, our Llama-style baseline still wins clean FP16 perplexity (`162.77` vs `179.54` pure neural; `148.69` vs `152.89` with 3-tier memory; and `132.43` vs `155.52` at `T=256`, `124.30` vs `147.94` at `T=2048` when both get learned distance decay) and our vanilla-RoPE Llama-style SDPA baseline runs faster in matched T4 synthetic steps.
2. **What Round 8 controls actually established:**
   * **Length extrapolation:** Learned per-head distance decay (`-r_h Δt`), not `SU(2)` geometry alone, drives flat `8×` extrapolation—and giving Llama that same bias makes Llama our strongest model overall (`132.43` at `T=256`, `124.30` at `T=2048`). With decay off, `SU(2)` still degrades ~3× less (`+52%` vs `+158%`).
   * **Low-bit block quantization (strictly causal, zero leakage):** Under block-linear fake quantization (`20.6%` of params), `SU(2)` had a worse post-hoc `W2A4` spike (`414.92` vs `206.22–263.44`), but roughly half the perplexity penalty in post-hoc `W4A4` (`+4.19` vs `+9.20`/`+9.21` PPL) and paired `W2A4` QAT (`+5.2%` vs `+9.8%–12.3%` vs FP16 continuation), overtaking vanilla-RoPE Llama in both regimes.
   * **Softmax-free, non-additive architecture:** Removing softmax and additive FFN residuals still comes within `0.028` nats of vanilla-RoPE Llama + 3-Tier, and our released underflow-safe Triton kernels + sparse copy deliver `1.65×` synthetic training-step speedup and `53%` lower peak VRAM (`81×` less `T=2048` attention VRAM).
3. **Remaining limitations:** All runs are single-seed at ~20–29M parameters on 12.3M sampled WikiText-103 tokens; quantization is simulated (fake-quantized block linears, no packed INT2/INT4 kernels); and physical spintronic hardware still faces the open engineering challenge of programmable $N\times N$ couplings and DAC/ADC overhead.
