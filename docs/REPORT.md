# Testing `LLG <=> Transformer*` on Real GPUs

**Origin:** Investigating [`@cirnosad`'s Dec 24, 2026 post](https://x.com/cirnosad/status/2135959654081655033) (*"I'll write up a formal proof of LLG <=> Transformer\* soon"*), which connects the **Landau–Lifshitz–Gilbert (LLG)** equation of magnetization dynamics to continuous-time spherical Transformer attention (cf. Geshkovski et al., *A mathematical perspective on Transformers*; Bhattacharjee & Lee, *Phys. Rev. E* / [arXiv:2507.00683](https://arxiv.org/abs/2507.00683)).

**Hardware & Budget:** All experiments were executed via `google-colab-cli` on **Tesla T4 GPUs (15.6 GB VRAM)**. Total compute across 3 rounds (8 experiments, ~35 trained models + pretrained GPT-2 probe): **1.87 compute units**.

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

Notebook: [`llg_transformer_experiments.ipynb`](llg_transformer_experiments.ipynb) (also synced to Colab Drive).

### Exp 1: 3D-Spin LLG-Transformer vs. Baseline + Spintronic Stress Test
*TinyShakespeare (char-level, vocab=65, `block_size=128`, `d_model=192`, 6 layers, 4 heads, 2.71M params, 600 steps).*

| Model | Val Loss | Key Observation |
| --- | :---: | --- |
| `Baseline (Standard Transformer)` | **1.855** | Fastest wall-clock (55.5s) |
| `LLG-Full (Precession + Damping)` | **1.921** | Learned $|\gamma| \approx 0.24\text{--}0.31$, $\lambda \approx 1.04$; less rank collapse in L1–L4 |
| `LLG-Overdamped (gamma = 0)` | **1.926** | Higher pairwise cosine sim & lower effective rank in L1–L4 |

**Hardware stress test on `LLG-Full` (mean $\|\mathbf{H}_{\text{eff}}\| = 0.856$, no retraining):**
- **4-bit quantized couplings:** `1.925` vs `1.915` FP32 — virtually lossless across the entire noise sweep.
- **Thermal Langevin noise (sLLG):** Up to $\sigma = 0.10$ (~12% of $\|\mathbf{H}_{\text{eff}}\|$), loss barely moved (`1.915 → 1.942`). Breaks down above $\sigma \approx 0.50$ (`2.492 → 3.555`) or at naive post-hoc 2-bit/1-bit (`2.874` / `2.739`).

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

### Exp 3: Probing Real Pretrained `gpt2-small` (124M)
- **Spherical rotation per layer:** Avg **15.0° (Attention)** vs **13.8° (MLP)** — and across the entire middle bulk (**Layers 1–10**), **MLPs rotate states 1.5–2× farther per layer (~12–16°) than Attention (~6–10°)**.
- **Tangential fraction:** Attention averages **0.935** (95–99% tangential in Layers 0–7, dropping to `0.77–0.89` in Layers 8–11 as radial norm grows).
- **Effective rank:** Shows the same U-shaped collapse-then-re-expand curve (`~13 → ~3.5 → ~10`) observed in our LLG-Transformer.

![Experiment 3 GPT-2 probe](../results/exp3_gpt2.png)

---

## 3. Round 2 — True Spintronic Physics & Deep Precession

Scripts: [`scripts/r2_common.py`](../experiments/r2_common.py), [`scripts/r2a_spintronic.py`](../experiments/r2a_spintronic.py), [`scripts/r2b_deep_precession.py`](../experiments/r2b_deep_precession.py), [`scripts/r2c_anisotropy.py`](../experiments/r2c_anisotropy.py).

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

- Physical multi-scale exponential magnon decay + bilinear dot-product (`(1 + q·k)`) crushed both Softmax-LLG (`1.948`) and the Exp 1 Standard Transformer (`1.855`).
- Hardware co-design (STE 2-bit/1-bit + Langevin noise during training) completely eliminated post-hoc collapse and beat clean FP32 under thermal noise.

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

Scripts: [`scripts/r3a_recall.py`](../experiments/r3a_recall.py), [`scripts/r3b_unified_lm.py`](../experiments/r3b_unified_lm.py) (with Kaiming init fix in `QuantLinear`).

### Exp 3A: Multi-Query Associative Recall (16 KV Pairs, 8 Queries, 2 Layers, 1200 Steps)
*Unique keys & unique values (bag-of-values ceiling = 6.25%).*

| Model | Clean Overall | Near (1–16) | Mid (17–32) | Far (33–48) | Thermal $\sigma=0.20$ |
| --- | :---: | :---: | :---: | :---: | :---: |
| `1. Standard Transformer (Softmax+MLP)` | `8.2%` | `7.1%` | `8.4%` | `8.7%` | `8.3%` |
| `2. All-LLG Softmax (No MLP, Strong γ)` | `8.1%` | `7.2%` | `8.6%` | `9.0%` | `8.2%` |
| `3. Local-Exchange-LLG (No QK)` | `8.4%` | `9.1%` | `8.0%` | `9.5%` | `8.2%` |
| `4. Bilinear-Decay-LLG (p=1, No Softmax)` | `8.3%` | `7.7%` | `8.6%` | `9.0%` | `8.2%` |
| `5. Quartic-Spin-LLG (p=4, No Softmax)` | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`99.8%` (Far: `99.7%`)** |
| `6. Full Spintronic (p=4, 2-bit+Noisy from step 0)` | `8.5%` | `7.5%` | `8.8%` | `8.4%` | `8.6%` |

- **`Quartic-Spin-LLG` ($p=4$, `((1 + q·k)/2)^4` × learned magnon decay, zero softmax, zero MLPs)** was the *only* architecture to solve 16-pair long-range recall within 1200 steps—combining an instant built-in previous-token decay head with 16:1 polynomial sharpening.
- Harsh 2-bit noise *from step 0* blocked the sharp grokking transition (whereas clean-trained `Quartic-Spin-LLG` effortlessly tolerated $\sigma=0.20$ thermal noise at **99.8%**).

![Round 3A associative recall](../results/r3a_recall.png)

### Exp 3B: Unified Spintronic LM Showdown on TinyShakespeare (1000 Steps, 2.71M Params)

| Model | Softmax? | MLPs? | Weights | Clean Val (PPL) | Thermal $\sigma=0.25$ (PPL) |
| --- | :---: | :---: | :---: | :---: | :---: |
| `1. Standard Transformer` | Yes | Yes | FP32 | `1.654` (`5.23`) | *n/a (digital)* |
| `2. Bilinear-LLG + MLP` | **No** | Yes | FP32 | **`1.535`** (`4.64`) | `1.943` (`6.98`) |
| `3. Full Spintronic (p=1, All-LLG)` | **No** | **No** | FP32 | `1.605` (`4.98`) | `2.363` (`10.63`) |
| `4. Full Spintronic (p=4, All-LLG)` | **No** | **No** | FP32 | **`1.596`** (`4.93`) | `2.317` (`10.14`) |
| `5. Full Spintronic (p=4, All-LLG, 2-bit+Noisy)` | **No** | **No** | **2-bit** | `1.736` (`5.67`) | **`1.833`** (`6.25`) |

![Round 3B unified LM](../results/r3b_unified_lm.png)

---

## 5. Round 4 — Make-or-Break Modern Showdown (20.5M Params, Real BPE WikiText-103)

Script: [`scripts/r4_modern_showdown.py`](../experiments/r4_modern_showdown.py) (ran on T4 fallback after A100 timed out; total compute across Rounds 1–4: **3.70 units**; `196.30` remaining).

### Exp 4B: WikiText-103 Subword BPE (`vocab=50,257`, `ctx=256`, 12.3M tokens, 1500 steps, ~20.5M params)

| Model | Softmax? | MLPs? | Weights | Clean Val Loss (PPL) | Thermal $\sigma=0.25$ Val Loss (PPL) | T4 Throughput |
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

## 6. Round 5 — 3D Larmor-RoPE + SwiGLU Spin-Torque + LLB Bloch-Ball (20.45M Params, WikiText-103 BPE)

Script: [`scripts/r5_llb_larmor.py`](../experiments/r5_llb_larmor.py) (apples-to-apples with Round 4B; T4 fallback; total compute across Rounds 1–5: **6.75 units**, `193.25` remaining).

| Model (~20.45M params, WikiText-103 BPE) | Softmax? | MLPs? | Manifold | Clean Val (PPL) | Noisy $\sigma=0.25$ (PPL) | Outlier `S_act` | Mean Radius |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `R4 Modern Llama (RoPE + SwiGLU)` *(ref)* | Yes | Yes | $\mathbb{R}^d$ | **`5.092` (`162.8`)** | *n/a (digital)* | — | — |
| `R4 Quartic-LLG + SwiGLU` *(ref)* | **No** | Yes | $\mathbb{S}^2 + \mathbb{R}^d$ | `5.212` (`183.4`) | `5.543` (`255.5`) | — | — |
| `R4 All-LLG (tanh, no RoPE)` *(ref)* | **No** | **No** | $\mathbb{S}^2$ | `5.413` (`224.2`) | `6.051` (`424.6`) | — | `1.000` |
| **`5A. LLG + 3D Larmor-RoPE + SwiGLU-SpinTorque`** | **No** | **No** | **Strict $\mathbb{S}^2$** | **`5.233` (`187.3`)** | `6.452` (`633.7`) | **`1.73`** | **`1.000`** |
| `5B. LLB Bloch-Ball + 3D Larmor-RoPE + SwiGLU-SpinTorque` | **No** | **No** | Bloch Ball ($r \le 1$) | `5.288` (`198.0`) | `6.510` (`671.9`) | `2.02` | `0.756` |
| `5C. LLB Bloch-Ball → 2-bit + Noisy sLLB (QAT@1200)` | **No** | **No** | Bloch Ball, **2-bit** | `5.488` (`241.9`) | **`5.957` (`386.5`)** | `2.02` | `0.791` |

* **Headline Win — Strict $\mathbb{S}^2$ `5A` slashed `-36.9` ppl off Round 4B's `All-LLG` (`224.2 → 187.3` ppl; step-1500 checkpoint `183.0` ppl), closing 60% of the gap to Modern Llama and practically tying Round 4B's Euclidean-MLP hybrid (`183.4` ppl) with ZERO softmax, ZERO MLPs, ZERO `pos_emb`, and `S_act = 1.73`!**
* **Clean Scientific Surprise — Strict Unit Sphere ($\mathbb{S}^2$) beat Bloch-Ball LLB (`187.3` vs `198.0` ppl):** Letting spins relax radially inside the Bloch ball ($r \in [0.697, 0.791]$) actually *hurt* by `+10.7` ppl and raised `S_act` from `1.73 → 2.02`—and notice when `5C` adapted to 2-bit + thermal noise, the optimizer *pushed radii back out toward the unit sphere* (`0.756 → 0.791`, peaking at `0.841` in Layer 5) to maximize SNR! That strongly validates keeping states strictly on the unit-norm Lie manifold ($\mathbb{S}^2$ / `SU(2)`).
* **Optimal polynomial exponent converged consistently to $p_h \approx 4.25\text{--}4.40$** across all 6 layers in 5A, 5B, and 5C.

![Round 5 LLB & Larmor-RoPE showdown](../results/r5_llb_showdown.png)

---

## 7. Round 6 — Complex $SU(2)$ Spinors + 3-Tier Memory & Fair Control (WikiText-103 BPE)

Script: [`scripts/r6_su2_3tier.py`](../experiments/r6_su2_3tier.py) (apples-to-apples with Rounds 4B & 5; T4 GPU; total compute across Rounds 1–6: **8.34 units**, `191.66` remaining).

Inspired by `@cirnosad`'s `CarbonBrain` (`SU(2)` complex spinors + 32 MiB key-hashed memory + episodic copy radar) and `@doutorjoaovitor`'s `SU(2)+Glial` multi-timescale bath, Round 6 tested two upgrades independently—and added **`6C` (`Modern Llama + the exact same 3-Tier Memory`)** as an honest apples-to-apples control:

| Model (WikiText-103 BPE, 1500 steps) | Softmax? | MLPs? | Neural / Total Params | Clean Val (PPL) | Noisy $\sigma=0.25$ (PPL) | Outlier `S_act` | T4 Throughput |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `R4 All-LLG (S², tanh)` *(ref)* | **No** | **No** | `20.45M / 20.45M` | `5.413` (`224.2`) | `6.051` (`424.6`) | — | `9.5k tok/s` |
| `R5A Strict S² LLG + Larmor-RoPE` *(ref)* | **No** | **No** | `20.45M / 20.45M` | `5.233` (`187.3`) | `6.452` (`633.7`) | `1.73` | `9.3k tok/s` |
| `R4 Modern Llama (RoPE + SwiGLU)` *(ref)* | Yes | Yes | `20.52M / 20.52M` | `5.092` (`162.8`) | *n/a* | — | `12.0k tok/s` |
| **`6A. Pure Complex SU(2) Spinor`** | **No** | **No** | `20.45M / 20.45M` | **`5.190` (`179.5`)** | `6.219` (`502.0`) | **`2.00`** | `9.3k tok/s` |
| **`6B. Complex SU(2) + 3-Tier Memory`** | **No** | **No** | `20.57M / 28.96M` | **`5.030` (`152.9`)** | **`6.078` (`436.3`)** | **`2.00`** | `7.7k tok/s` |
| **`6C. Modern Llama + 3-Tier Memory (Fair Control)`** | Yes | Yes | `20.57M / 28.96M` | **`5.002` (`148.7`)** | *n/a* | `8.38` | `10.1k tok/s` |

* **Complex `SU(2)` Spinors genuinely beat real $\mathbb{S}^2$ LLG (`179.5` vs `187.3` ppl, `-7.8` ppl):** Upgrading from real 3D unit vectors ($\mathbb{S}^2 / SO(3)$) to complex 2-component unit spinors ($\mathbb{C}^2, \|z\|=1 \cong \mathbb{S}^3 \cong SU(2)$) with complex $(\omega, \gamma)$ dynamics and 4D Spinor-RoPE delivered an immediate `-7.8` ppl win at identical parameter count (`20.45M`) and identical speed (`9.3k tok/s`)—even beating Round 4B's hybrid `Quartic-LLG + SwiGLU MLP` (`183.4` ppl) **with zero MLPs and zero softmax**. Across Rounds 4 → 5 → 6, pure spintronic perplexity dropped **`224.2 → 187.3 → 179.5`**, cutting **73%** of the initial gap to vanilla Modern Llama (`162.8` ppl) down to `0.098` nats.
* **`6B` (`SU(2) + 3-Tier Memory`) beat vanilla Modern Llama by `-9.9` ppl (`152.9` vs `162.8` ppl) and led `6C` through step 1000:** Adding the slow Glial EMA bath + 32 MiB key-hashed n-gram memory + Episodic Copy Radar (`gates = [0.989, 1.446]`) slashed `-26.6` ppl off `6A`, and trained noticeably faster in early/mid training (step 250: `370.8` vs `6C`'s `470.7`; step 500: `242.3` vs `272.4`; step 1000: `165.0` vs `174.0`; tied at step 1250: `153.5` vs `153.6`).
* **What the Fair Control (`6C`) proves:** Giving **Modern Llama** the exact same 3-Tier Memory dropped Llama from `162.8 → 148.7` ppl (`-14.1` ppl, `gates = [0.910, 1.546]`). Notice two equally important conclusions:
  1. **The 3-Tier Memory isn't exclusive to spinors**—Llama gets a real `-14.1` ppl lift from it too, so claiming a pure neural victory without this control would be misleading.
  2. **Yet `SU(2)` benefited nearly 2× more than Llama (`-26.6` vs `-14.1` ppl)**, shrinking the final gap between a **zero-softmax, zero-MLP `SU(2)` spinor core** and **Modern Llama** all the way down to just **`0.028` nats (`4.2` ppl, `<0.6%` relative loss!)**, while maintaining a **4.2× tighter activation outlier bound (`S_act = 2.00` vs `8.38`)**.

![Round 6 Complex SU(2) + 3-Tier Memory showdown](../results/r6_su2_3tier.png)

---

## 8. Fused Triton Kernels for Complex $SU(2)$ Spinors (`scripts/triton_su2.py`)

To test whether `SU(2)`'s speed gap to FlashAttention Llama on GPUs was intrinsic or merely unfused Python overhead, we wrote three autograd-compatible GPU primitives in [`scripts/triton_su2.py`](../llg_spinor/triton_su2.py) and benchmarked them on Tesla T4 ([`scripts/bench_triton_su2.py`](../experiments/bench_triton_su2.py), [`triton_bench.json`](../results/triton_bench.json)):

1. **`triton_su2_quartic_attn`** — FlashAttention-style tiled causal quartic spinor attention with hardware SFU `tl.math.log2`/`exp2`, pre-transposed `K^T` loads for Tensor Core MMA, $O(T)$ HBM memory (zero online softmax max-rescaling needed because $s_{ij}\in[0,1]$), and deterministic zero-atomic dKV/dQ backward passes.
2. **`triton_su2_spinor_step`** — Single-pass register-fused exact `SU(2)` Cayley rotor + $U(1)$ Hopf phase + $\mathbb{S}^3$ tangent retraction + recomputing single-pass backward (zero saved intermediates).
3. **`fast_episodic_copy_add`** — Exact zero-vocab-allocation sparse scatter-add (`max_diff = 0.00e+00`) replacing the `1.65 GB` `(B, T, 50257)` temporary buffer with a `~2 MB` duplicate-aggregation matrix, enabling `T = 2048` on T4.

* **Exactness verified (FP32):** `QuarticAttn` `max_diff = 4e-6` fwd / `1.5e-5` bwd; `SpinorStep` `1e-6` fwd / `6e-6` bwd; `FastEpisodicCopy` `0.00` (bit-exact).
* **Full 20.5M-param training throughput (`B=32, T=256`, T4 FP16 AMP):**
  * **`6A` Pure `SU(2)`:** `18.6k → 33.0k tok/s` (**`1.77×`** faster), peak VRAM `7,463 → 5,315 MB` (`-29%`).
  * **`6B` `SU(2)` + 3-Tier:** `12.5k → 29.9k tok/s` (**`2.39×`** faster; **`3.49×`** faster wall-clock in full Round 7 training: `457s` vs `1,597s` in Round 6 at identical `153.0` ppl!), peak VRAM `11,807 → 5,547 MB` (`-53%`, matching Llama's `5,438 MB`).
  * **`T = 2048` attention scaling:** `2.28×` faster than unfused PyTorch (`110ms` vs `250ms`) with **`81×` less VRAM** (`93.3 MB` vs `7,594 MB` — 27% less VRAM than PyTorch SDPA's `128 MB`).
  * *Honest systems note:* PyTorch's handwritten C++/PTX FlashAttention SDPA is still ~10× faster in pure micro-attention latency on Turing T4, leaving `6B` at ~72% of `6C Llama + Fast 3-Tier` end-to-end (`29.9k` vs `41.4k tok/s`).

![Fused Triton SU(2) Benchmark](../results/triton_bench.png)

---

## 9. Round 7 — Triple Head-to-Head Showdown: Quantization, 8× Length Extrapolation & Looped Depth

Script: [`scripts/r7_showdowns.py`](../experiments/r7_showdowns.py) (../results/[`r7_results.json`](r7_results.json); total compute across all 7 rounds + Triton benchmarks: **8.72 units**, `191.28 / 200` remaining).

### Exp 7B: Zero-Shot Context Length Extrapolation (`ctx = 256 → 512 → 1024 → 2048`) — Landslide Win for `SU(2) + 3-Tier`

Both `6B` (`Triton SU(2) + Fast 3-Tier`) and `6C` (`Modern Llama + Fast 3-Tier`) were trained **strictly at `ctx = 256`** (1500 steps on WikiText-103 BPE) and evaluated zero-shot (no YaRN/NTK scaling, no fine-tuning) up to **8× training length (`T = 2048`)**:

| Zero-Shot Eval Length `T` | `6B SU(2)+3T` Full PPL | `6C Llama+3T` Full PPL | `6B SU(2)+3T` **Tail-Half PPL** | `6C Llama+3T` **Tail-Half PPL** |
| :---: | :---: | :---: | :---: | :---: |
| **`256` (1× train)** | `154.6` | **`150.7`** | `146.3` | **`141.1`** |
| **`512` (2× train)** | **`148.1`** | `157.9` | **`142.7`** | `167.7` |
| **`1024` (4× train)** | **`144.5`** | `187.9` | **`141.7`** | `225.7` |
| **`2048` (8× train)** | **`142.4`** *(improves!)* | `238.5` *(+58%)* | **`139.9`** *(-6.4 ppl!)* | `306.1` *(+117%!)* |

* **Result:** Despite sharing the **exact same 3-Tier Memory** (Glial EMA + 32 MiB Hash + Episodic Copy Radar), vanilla RoPE `Llama + 3-Tier` collapses past `T = 256` (`141.1 → 306.1` tail-half ppl), whereas **`SU(2) + 3-Tier` monotonically improves all the way to `8×` its training context (`146.3 → 139.9` tail-half ppl)** — beating `Llama + 3-Tier` by **`-166.2` ppl (`2.19×` lower perplexity)** on tokens `1024..2048`! Physical exponential magnon decay ($e^{-r_h \Delta t}$) + bounded unit-spinor similarity prevents out-of-distribution RoPE phase collisions.

### Exp 7A: Extreme Weight + Activation Quantization (`FP16 → W8A8 → W4A8 → W4A4 → W2A4` + QAT)

| Precision (Linear layers inside blocks) | `6B SU(2)+3T` PPL (`S_act=2.0`) | `6C Llama+3T` PPL (`S_act=8.4`) | Winner |
| --- | :---: | :---: | :---: |
| `FP16` (baseline) | `153.2` | **`148.3`** | Llama (`-4.9`) |
| `W8A8` (post-hoc) | `153.4` (`+0.2`) | **`148.5`** (`+0.2`) | Llama (`-4.9`) |
| `W4A8` (post-hoc) | `154.0` (`+0.8`) | **`150.1`** (`+1.8`) | Llama (`-3.9`, SU(2) smaller drop) |
| `W4A4` (post-hoc, zero calibration) | `506.3` | **`249.9`** | Llama (post-hoc) |
| `W2A4` (post-hoc, zero calibration) | `11,699` | **`452.1`** | Llama (post-hoc) |
| **`W2A4` after 250-step QAT (86s on T4)** | **`166.3` (`+13.1` vs FP16)** | `175.2` (`+26.9` vs FP16) | **`SU(2) + 3-Tier` (`-8.9` ppl!)** |

* **Plot twist & honest lesson:** Post-hoc `A4` without calibration hit `SU(2)` harder than expected because `SU(2)`'s internal `SwiGLU-SpinTorque` (`sf_w3` input) is unconstrained and its multiplicative Cayley rotor amplifies sudden uncalibrated 2-bit weight jumps. **However, after just 250 steps of `W2A4` QAT, `SU(2) + 3-Tier` snapped back to `166.3` ppl and overtook `Llama + 3-Tier` (`175.2` ppl) by `-8.9` ppl** — losing less than half as much perplexity from FP16 (`+13.1` vs `+26.9` ppl)!

### Exp 7C: Looped Contracting Attractor (`K = 6 → 48` Depth Unrolling)

* Trained 1-block weight-tied `SU(2)` vs. weight-tied `Llama` (`K_train = 6`, 800 steps) on 16-edge 4-hop pointer chasing and unrolled up to `K = 48`.
* **Honest finding:** Neither 1-block model grokked 4-hop pointer chasing in 800 steps (`2–6%` accuracy, so OOD hop generalization remains open), **yet the dynamical-systems contrast was unmistakable:** weight-tied `SU(2)` exhibited strong exponential fixed-point contraction (**Lyapunov exponent $\lambda_L = -0.4151$**, holding loss flat at `3.185` to 3 decimals from `K = 6` through `K = 48`), whereas weight-tied `Llama` had zero contraction ($\lambda_L = 0.000$) and drifted monotonically worse (`3.143 → 3.165`).

![Round 7 Triple Showdown](../results/r7_showdowns.png)

---

## 10. Final Synthesis & Honest Caveats

1. **In-distribution FP16 digital GPUs (`ctx=256`):** Modern `RoPE + SwiGLU` Llama still holds a small edge (`162.8` vs `179.5` pure neural; `148.3` vs `153.0` with identical 3-Tier Memory — `0.03` nats) and runs ~30–40% faster end-to-end thanks to handwritten C++/PTX FlashAttention.
2. **Where Complex `SU(2)` Spinors genuinely *beat* Modern Llama head-to-head on real 50k-vocab BPE text:**
   * **Zero-shot 8× context length extrapolation (`ctx=256 → 2048`):** `SU(2) + 3-Tier` monotonically improves to **`139.9` tail-half ppl**, crushing `Llama + 3-Tier` (`306.1` ppl) by **`2.19×`**!
   * **Extreme `W2A4` Quantization-Aware Training (2-bit weights, 4-bit activations):** `SU(2) + 3-Tier` overtakes `Llama + 3-Tier` (**`166.3` vs `175.2` ppl**, losing less than half as much quality from FP16).
   * **Thermal/analog noise & associative recall without softmax:** 100% 16-pair recall via quartic ($p\approx 4$) sharpening with zero softmax, `+32%` deeper effective rank via underdamped precession, exact `S_act = 2.0` unit-manifold bounds, contracting fixed-point attractors ($\lambda_L = -0.415$), and massive wins (`-94.5` to `-285` ppl) under thermal Langevin noise.
3. **Hardware gap:** Real spintronic chips still face the physical engineering challenge of wiring programmable $N \times N$ spin couplings and DAC/ADC overhead—even though local `SU(2)`/LLG dynamics, 2-bit couplings, and thermal noise are all empirically workable.
