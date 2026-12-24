# Are Transformers Just Overdamped Magnets? Seven Rounds of GPU Experiments on LLG & Complex SU(2) Spinor Language Models

It started with a cryptic one-line post on X from `@cirnosad`:

> *"I'll write up a formal proof of LLG <=> Transformer\* soon."*

In physics, **LLG** is the **Landau–Lifshitz–Gilbert equation**—the 1935/1955 differential equation governing how microscopic magnetic moments $\mathbf{m}_i(t) \in \mathbb{S}^2$ evolve inside a ferromagnet:

$$\frac{d\mathbf{m}_i}{dt} = \underbrace{-\gamma\,(\mathbf{m}_i \times \mathbf{H}_{\text{eff},i})}_{\text{Larmor precession (energy-conserving rotation)}} \;-\; \underbrace{\lambda\,(\mathbf{m}_i \times (\mathbf{m}_i \times \mathbf{H}_{\text{eff},i}))}_{\text{Gilbert damping (tangent-plane energy descent)}}$$

Wait: what does micromagnetics have to do with GPT?

If you normalize token embeddings onto a unit sphere (LayerNorm / RMSNorm), a continuous-time self-attention update projects each token's weighted average of neighbors onto the tangent plane of the sphere: $(I - \mathbf{m}_i\mathbf{m}_i^\top)\mathbf{H}_i = -\mathbf{m}_i \times (\mathbf{m}_i \times \mathbf{H}_i)$. **That is literally the overdamped ($\gamma = 0$) Gilbert damping term of LLG**—a link formalized in the interacting-particle Transformer literature (Geshkovski et al., 2023–2025; Bhattacharjee & Lee, 2026).

Instead of debating the math in the abstract, we spent **8.7 Colab compute units** across **7 rounds of empirical GPU experiments** (plus custom fused Triton kernels) to test every piece of the claim—from 2.7M-param TinyShakespeare and real `gpt2-small` up to 20.5M-param 50k-vocab WikiText-103 BPE against a **modern RoPE + SwiGLU + FlashAttention Llama baseline**, with honest fair controls.

Here is what actually held up, what failed, and the two regimes where a **zero-softmax, zero-MLP Complex `SU(2)` Spinor LM** genuinely beat Modern Llama head-to-head.

---

## 1. What Holds Up in Real `gpt2-small`—and What Breaks Immediately

Before training anything new, we probed pretrained `gpt2-small` (124M) by measuring how much each Attention and MLP sublayer moves token vectors *tangentially* on the hypersphere vs. radially:

- **Attention really is ~94% tangential** (95–99% in Layers 0–7), closely matching Gilbert damping on $\mathbb{S}^{d-1}$.
- **But MLPs do 1.5–2× more angular work than Attention** across bulk layers (`12–16°` rotation vs. `6–10°`). Any "Transformers = pure LLG" claim that ignores MLPs is missing the majority of the dynamics.

---

## 2. Turning Precession Back On Resists Rank Collapse

Standard normalized self-attention corresponds to the **overdamped** limit ($\gamma = 0$) of LLG, where every token simply slides downhill toward its neighbors' mean—causing deep representations to collapse toward a single cluster.

In a 16-layer MLP-free ablation on TinyShakespeare (Round 2B), turning on underdamped **Larmor precession** ($|\gamma|/\lambda \approx 1.4$) monotonically beat overdamped LLG on every metric:
- Better validation loss (`1.980` vs `2.038`),
- **28% less token collapse** (mean cosine similarity `0.157` vs `0.217`), and
- **+32% higher minimum effective rank** (`63.4` vs `48.1`).
- Left unconstrained, the optimizer *pushed* $|\gamma|/\lambda$ upward with depth (`1.34 → 1.48`).

---

## 3. Killing Softmax (and Why $p = 4$ Solves Needle-in-a-Haystack Recall)

Global `exp`/`sum` softmax is unnatural for analog/spintronic hardware. Replacing softmax with local **multi-scale exponential magnon decay** ($e^{-r_h \Delta t}$) + bilinear similarity (`p = 1`) actually *beat* Softmax-LLG on TinyShakespeare (`1.644` vs `1.948`), **but failed completely on 16-pair Associative Recall (`~8%` accuracy)** because linear dot-product similarity averages out the needle.

Raising the bounded similarity to a **quartic polynomial power**—with zero softmax and zero MLPs:

$$s_{ij} = \left(\frac{1 + \langle q_i, k_j \rangle}{2}\right)^{p_h} e^{-r_h (i - j)}, \qquad p_h \approx 4$$

was the **only** softmax-free architecture to snap to **100.0% accuracy** across all 16 pairs (distances up to 48 tokens), holding **99.8% accuracy** even under $\sigma = 0.20$ thermal Langevin noise. When $p_h$ was made learnable on WikiText-103 BPE (Round 5), all 6 layers converged spontaneously to **$p_h \approx 4.25\text{–}4.40$**.

---

## 4. Reality Check at 20.5M BPE Scale—and Climbing From 224 → 153 Perplexity

On real 50,257-vocab GPT-2 BPE WikiText-103 (`ctx = 256`, 1500 steps = 12.3M tokens, ~20.5M neural params), our first pure spintronic model (`R4 All-LLG`) got crushed by a modern `RoPE + SwiGLU + RMSNorm` Llama baseline (`224.2` vs `162.8` ppl).

Over Rounds 5 and 6, we tested four physics-inspired upgrades apples-to-apples:

1. **3D Larmor-RoPE + SwiGLU Spin-Torque inside the Cayley step (`5A`, strict $\mathbb{S}^2$):** Slashed **`-36.9` ppl** (`224.2 → 187.3` ppl) with zero MLPs and an activation outlier ratio of **`S_act = 1.73`**.
2. **Bloch-Ball LLB (`5B`, allowing radial length $0 \le r \le 1$):** Surprisingly *hurt* by `+10.7` ppl (`198.0` vs `187.3`). Even more telling: when adapting to 2-bit weights + thermal noise (`5C`), the optimizer pushed spin radii *back out toward the unit sphere* to maximize SNR. **Strict unit-manifold geometry beats radial slack.**
3. **Upgrading real $\mathbb{S}^2$ ($SO(3)$) to Complex `SU(2)` Spinors (`6A`, $\mathbb{C}^2, \|z\|=1 \cong \mathbb{S}^3$ with Hopf $U(1)$ phase & 4D Spinor-RoPE):** Slashed another **`-7.8` ppl** (`187.3 → 179.5` ppl) at identical `20.45M` params and identical speed—cutting **73%** of the gap to vanilla Llama (`162.8` ppl) with zero softmax and zero MLPs!
4. **Adding 3-Tier Memory (`6B`, inspired by `@cirnosad`'s `CarbonBrain` and `@doutorjoaovitor`'s `SU(2)+Glial`):** Fast `SU(2)` spinor core + slow EMA Glial bath + 32 MiB causal n-gram Hash Table + Episodic Copy Radar dropped perplexity to **`152.9` ppl**—beating vanilla Modern Llama (`162.8`) by `-9.9` ppl.

**The crucial fair control (`6C`):** We gave **Modern Llama** the *exact same* 3-Tier Memory (`20.57M` neural / `28.96M` total). Llama also dropped from `162.8 → 148.7` ppl (`-14.1` ppl). So 3-Tier Memory helps both architectures—yet `SU(2)` gained nearly **2× more** (`-26.6` vs `-14.1` ppl), shrinking the clean `ctx=256` gap to just **`0.028` nats (`4.2` ppl)** while maintaining a **4.2× tighter activation outlier bound (`S_act = 2.00` vs `8.38`)**.

![Round 6 Progression](../results/r6_su2_3tier.png)

---

## 5. Writing Fused Triton Kernels (2.4×–3.5× Real Speedup, 81× Less `T=2048` VRAM)

Because $s_{ij} \in [0, 1]$ is bounded without softmax exponent overflow, a **Flash-style tiled Triton kernel for `SU(2)` Quartic Attention** needs **zero online softmax max-rescaling**. Combined with a register-fused single-pass `SU(2)` Cayley+Hopf step kernel and a bit-exact zero-vocab-allocation Episodic Copy scatter-add (`scripts/triton_su2.py`):

- **`6B` real end-to-end training jumped `3.49×` faster** (`1,597s → 457s` on T4 for 1500 steps at identical `153.0` ppl) and cut peak VRAM by **53%** (`11.8 GB → 5.5 GB`).
- At `T = 2048`, fused Triton attention used **`93 MB` VRAM vs `7,594 MB` unfused (`81×` less)**—even 27% less than PyTorch SDPA (`128 MB`)—while running at ~72% of FlashAttention Llama's end-to-end training throughput.

![Triton Benchmark](../results/triton_bench.png)

---

## 6. Round 7: Where Complex `SU(2)` Spinors Actually *Beat* Modern Llama Head-to-Head

Using our fast Triton kernels, we ran three targeted showdowns comparing **`6B` (`SU(2) + 3-Tier`)** vs **`6C` (`Llama + 3-Tier`)**:

### Win #1 — Zero-Shot 8× Context Length Extrapolation (`ctx = 256 → 2048`)
Evaluated zero-shot (no YaRN, no fine-tuning) on continuous WikiText-103 validation sequences up to 8× training length:

| Zero-Shot Context `T` | `6B SU(2)+3T` Full PPL | `6C Llama+3T` Full PPL | `6B SU(2)+3T` **Tail-Half PPL** | `6C Llama+3T` **Tail-Half PPL** |
| :---: | :---: | :---: | :---: | :---: |
| `256` (1× train) | `154.6` | **`150.7`** | `146.3` | **`141.1`** |
| `512` (2× train) | **`148.1`** | `157.9` | **`142.7`** | `167.7` |
| `1024` (4× train) | **`144.5`** | `187.9` | **`141.7`** | `225.7` |
| **`2048` (8× train)** | **`142.4`** | `238.5` | **`139.9`** | `306.1` |

Even with identical 3-Tier Memory, RoPE Llama collapses (`141.1 → 306.1` tail-half ppl), while **`SU(2) + 3-Tier` monotonically improves all the way to `8×` training length (`146.3 → 139.9` ppl)**—beating Llama by **`2.19×`** on tokens `1024..2048`!

### Win #2 — Extreme `W2A4` Quantization-Aware Training (2-bit Weights, 4-bit Activations)
Post-hoc `W4A4`/`W2A4` without calibration actually hurt `SU(2)` more than Llama (the internal SwiGLU spin-torque isn't unit-norm and the multiplicative rotor amplifies sudden uncalibrated 2-bit jumps). **But after just 250 steps (86 seconds) of `W2A4` QAT, `SU(2) + 3-Tier` snapped to `166.3` ppl and overtook `Llama + 3-Tier` (`175.2` ppl) by `-8.9` ppl**—losing less than half as much quality from FP16 (`+13.1` vs `+26.9` ppl).

### Contracting Fixed-Point Dynamics (`K = 6 → 48`)
In a weight-tied looped test (Exp 7C), neither 1-block model grokked 4-hop pointer chasing in 800 steps, but the dynamical-systems contrast was stark: weight-tied `SU(2)` locked onto an exponential fixed-point attractor (**Lyapunov rate $\lambda_L = -0.415$**, loss flat at `3.185` from `K = 6` to `K = 48`), whereas weight-tied Llama had $\lambda_L = 0.000$ and drifted steadily worse (`3.143 → 3.165`).

![Round 7 Triple Showdown](../results/r7_showdowns.png)

---

## Bottom Line

Transformers aren't *literally* magnets—on clean digital GPUs at fixed training length, FlashAttention Llama is still faster and `0.03` nats sharper. **But treating attention as continuous-time `SU(2)` spinor physics is not just a cute metaphor:**

1. You can throw away both **softmax** and **Euclidean MLPs** and land within `0.028` nats of a modern Llama baseline.
2. Keeping representations strictly on the unit-norm `SU(2)` manifold with physical exponential magnon decay unlocks **monotonic 8× zero-shot length extrapolation** (`139.9` vs `306.1` ppl) and **superior `W2A4` low-bit quantization** (`166.3` vs `175.2` ppl).
3. Everything—PyTorch models, fused Triton kernels, and all 7 experiment scripts—is reproducible on a single T4 GPU for under 9 Colab compute units.
