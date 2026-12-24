# What Happened When We Replaced Transformer Residual Updates With Spinor Rotations?

It started with a one-line post on X from `@cirnosad` claiming a formal link between the **Landau–Lifshitz–Gilbert (LLG)** equation of micromagnetics and Transformers.

In an idealized continuous-time model with unit-normalized 3D spins $\mathbf{m}_i \in \mathbb{S}^2$, tangent-projected attention shares its exact mathematical form with the damping component of Landau–Lifshitz dynamics:

$$-\mathbf{m}_i \times (\mathbf{m}_i \times \mathbf{H}_i) = (I - \mathbf{m}_i\mathbf{m}_i^\top)\mathbf{H}_i$$

Real Transformers are much messier—unconstrained residual streams, dense MLPs, multi-head causal masks, and high dimensions where a 3D cross product doesn't directly apply. Instead of arguing theory in the abstract, we used that correspondence as an **architectural design principle** across **8 rounds of T4 GPU experiments**, custom **fused Triton kernels**, and an adversarial peer review that caught two real mistakes in our earlier drafts and pushed us to run the decisive Round 8 controls.

Here is the honest result—what worked, what didn't, and what surprised us once we isolated the confounds.

---

## 1. Early `S²` Ablations: Precession and Softmax-Free Attention

On four short `gpt2-small` prompts, attention updates had a mean tangential norm fraction of ~0.94, while MLPs produced larger angular displacements across most middle layers—a quick reminder that any model replacing residual updates needs strong token-local nonlinear fields.

Two early single-seed findings on TinyShakespeare and synthetic recall motivated scaling up:

- **Precession resisted rank collapse in a genuinely MLP-free 16-layer `S²` model (Round 2B):** Turning on underdamped Larmor precession ($|\gamma|/\lambda \approx 1.4$) raised minimum effective rank from `48.1` to `63.4` (`+32%`) and improved validation loss (`2.038 → 1.980`) over zero-precession ($\gamma=0$) `S²` updates.
- **Quartic sharpening (`p=4`) solved 16-pair associative recall without softmax (Round 3A):** Bounded similarity $((1 + \langle q_i, k_j\rangle)/2)^p e^{-r_h(i-j)}$ hit `100.0%` at `p=4` where bilinear (`p=1`) sat near the `~8.3%` chance baseline. *(Honest caveat: this did not replicate under Round 4A's changed initialization without warmup, where both models remained at ~8%.)*

---

## 2. Scaling to WikiText-103 BPE: Our Llama-Style Baseline Won In-Distribution

Moving to 50,257-vocab GPT-2 BPE WikiText-103 (`ctx = 256`, `12.288M` sampled training tokens from the first ~15M tokens, ~20.5M neural parameters), our modern **Llama-style baseline (RoPE + SwiGLU + PyTorch causal SDPA)** won cleanly at the training context (`162.77` ppl).

Iterating on the spinor architecture closed most—but not all—of the pure-neural gap:

| Pure-Neural Model (`ctx=256`, ~20.5M params) | Val PPL |
| --- | :---: |
| `R4 All-LLG` (`S²`, tanh local field, no rotary encoding) | `224.22` |
| `R5B Variable-Radius` (Bloch-ball inspired, rotary encoding + SwiGLU field) | `198.02` |
| `R5A Strict S²` (unit 3D spins + rotary encoding + SwiGLU field) | `187.31` |
| **`R6A Complex SU(2)` (unit quaternions + common $U(1)$ phase + SwiGLU field)** | **`179.54`** |
| **`R4 Llama-style Transformer` (RoPE + SwiGLU + causal SDPA)** | **`162.77`** |

Note an important clarification we got wrong in earlier notes: our Rounds 5–8 spinor blocks are **not MLP-free**. They contain a full-sized SwiGLU network (`3.98M` weights across 6 layers) that generates the token-local field driving the unit-quaternion rotation and normalized tangent retraction—there is no *additive* Euclidean FFN residual, which is a distinct geometric constraint rather than eliminating feed-forward parameters.

When we added the **same strictly causal 3-tier memory** (slow multi-timescale EMA bath + 32 MiB causal n-gram hash table + episodic suffix-copy mechanism) to both models in Round 6 (`28.96M` total params), both improved substantially and the `ctx = 256` gap narrowed to **`0.028` nats** (`152.89` vs `148.69` ppl).

![Rounds 4 to 6 Progression](../results/r6_su2_3tier.png)

---

## 3. Fused Triton Kernels: `1.65×` Throughput & `-53%` Peak VRAM

Unfused PyTorch materialized multiple `(B, H, T, T)` FP32 attention tensors and a `1.65 GB` dense `(B, T, 50257)` copy buffer. We wrote three GPU primitives in [`llg_spinor/triton_su2.py`](../llg_spinor/triton_su2.py):

1. **`triton_su2_quartic_attn`**: Tiled causal power-law attention with online `log2` row-max shifting (preventing FP16 underflow even at `sim=0.1, p=8`, verified to `0.00` at `T=1` and `2.44e-4` = 1 FP16 ULP at `T=64`, plus irregular `T=1..513` FP32 fwd+bwd gradients to `≤3.6e-5`) and $O(T)$ HBM memory.
2. **`triton_su2_spinor_step`**: Register-fused unit-quaternion left rotation + common phase rotation + normalized tangent retraction with a recomputing single-pass backward.
3. **`fast_episodic_copy_add`**: Duplicate-aggregating sparse scatter-add eliminating the dense `(B, T, V)` copy distribution (`O(BT²)` auxiliary memory, `O(BT³)` compute, strictly FP32 `bmm`).

In matched synthetic training-step benchmarks on a T4 (`B=32, T=256`, FP16 AMP, verified on the released kernels):
- Pure `SU(2)`: **`18.4k → 22.2k tok/s` (`1.21×`)**, peak VRAM `-30%` (`7,462 → 5,257 MB`).
- `SU(2) + 3-Tier`: **`663.0 → 400.9 ms/step` (`1.65×`, `12.4k → 20.4k tok/s`)**, peak VRAM **`-53%`** (`11,807 → 5,494 MB`), vs. vanilla-RoPE Llama-style + Fast 3-Tier at `39.2k tok/s`.
- At `T = 2048`, fused Triton attention used **`93.3 MB` vs `7,594 MB` unfused (`81×` less VRAM, `27%` below PyTorch SDPA's `128 MB`)** with `22.0ms` forward, trading Turing backward register pressure (`351ms` total vs `250ms` unfused / `9.4ms` SDPA) for underflow safety and linear memory.

![Triton Benchmark](../results/triton_bench.png)

---

## 4. Round 8: Isolating the Confounds (Two Big Scientific Corrections)

In Round 7, `SU(2) + 3-Tier` crushed vanilla-RoPE `Llama + 3-Tier` at 8× context (`139.9` vs `306.1` tail ppl) and appeared to win `W2A4` QAT (`166.3` vs `175.2`). **Adversarial peer review caught two huge problems:**
1. Round 7A's global `xf.abs().amax()` activation quantization leaked future tokens across sequence positions and batch elements!
2. Round 7B compared an `SU(2)` model *with* learned exponential distance decay against a vanilla-RoPE Llama *without* distance decay—confounding geometry with an ALiBi-like distance bias!

So in **Round 8** ([`experiments/r8_controlled_ablation.py`](../experiments/r8_controlled_ablation.py)), we ran the exact controlled experiments on **shared precomputed training batches** and **fixed target spans**:

### Finding A — Learned Distance Decay Drives `8×` Extrapolation (and Makes Llama-Style Best Overall)

Scoring the **exact same 20,480 target tokens** under prefix lengths `T = 256, 512, 1024, 2048`:

| 2×2 Controlled Model (identical 1,500 batches + 3-Tier) | `T=256` | `T=512` | `T=1024` | `T=2048` | Change (`256 → 2048`) |
| --- | :---: | :---: | :---: | :---: | :---: |
| **`M1. SU(2) + Decay + 3T`** | `155.52` | `147.87` | `147.93` | `147.94` | **`-4.9%`** (flat from 2× to 8×) |
| `M2. SU(2) No-Decay + 3T` | `173.42` | `217.44` | `245.76` | `263.96` | `+52.2%` |
| **`M3. Llama + Decay + 3T`** | **`132.43`** | **`124.29`** | **`124.30`** | **`124.30`** | **`-6.1%`** (**best overall!**) |
| `M4. Llama No-Decay (RoPE) + 3T` | `154.50` | `172.86` | `258.66` | `398.47` | `+157.9%` |

- **Distance decay—not `SU(2)` geometry alone—is what turns `8×` extrapolation flat.** Giving Llama the exact same learned per-head `-r_h(i - j)` bias not only locked it flat through `T = 2048`, it also cut Llama's perplexity by `-22.1` ppl at `T = 256` (`154.5 → 132.4`) and up to `-274.2` ppl at `T = 2048` (`398.5 → 124.3`), staying `23.1–23.6` ppl ahead of `SU(2) + Decay` across every length!
- **Geometry still had a real secondary effect:** with decay turned OFF in both models (`M2` vs `M4`), `SU(2)` degraded `+52%` while vanilla-RoPE Llama blew up `+158%`.

![Round 8 2x2 Length Isolation](../results/r8_length_isolation.png)

### Finding B — Strictly Causal `W4A4` & `W2A4` Quantization: `SU(2)` Cuts Degradation Roughly in Half

Fixing activation quantization to strictly causal per-token scaling (`amax(dim=-1, keepdim=True)`, verified `0.0` prefix/batch leakage on GPU) and evaluating block-linear fake quantization (`20.6%` of total params) on identical validation batches with a **paired 250-step FP16 continuation control**:

| Model | `FP16` | Causal `W4A4` Post-Hoc | `FP16` Cont (250st) | Causal `W2A4` QAT (250st) | **QAT Cost vs FP16 Cont** |
| --- | :---: | :---: | :---: | :---: | :---: |
| **`M1. SU(2) + Decay + 3T`** | `151.98` | **`156.17` (`+4.19`)** | `149.01` | **`156.81`** | **`+7.80` (`+5.2%`)** |
| `M4. Llama (RoPE) + 3T` | `151.05` | `160.25` (`+9.20`) | `146.59` | `160.91` | `+14.32` (`+9.8%`) |
| `M3. Llama + Decay + 3T` | `129.38` | `138.59` (`+9.21`) | `126.42` | `142.03` | `+15.61` (`+12.3%`) |

Once the leaky global `amax()` bug was removed, **a nuanced quantization pattern emerged:**
- `SU(2)`'s unit-quaternion block inputs (`qkv` and `ffn_in`) stay pinned at exact `max/RMS = 2.00` vs `4.70–5.15` for Llama-style (while `proj` reaches `8.28` vs `9.01–9.38` and the unconstrained SwiGLU intermediate hits `39.3` vs `34.8–35.8`).
- In *post-hoc* `W2A4` (no QAT), `SU(2)` degraded worse (`414.92` vs `206.22–263.44`).
- In **post-hoc `W4A4`** and **paired `W2A4` QAT**, however, **`SU(2)` incurred roughly half the perplexity penalty (`+4.19` vs `+9.20` PPL at `W4A4`; `+5.2%` vs `+9.8%`–`12.3%` at `W2A4` QAT vs FP16 continuation)**, overtaking vanilla-RoPE Llama (`M4`) in both `W4A4` (`156.17` vs `160.25`) and `W2A4` QAT (`156.81` vs `160.91`)—while `Llama + Decay` (`M3`) still held the lowest absolute `W2A4` perplexity (`142.03`) due to its FP16 lead. (Since Round 8B compares full architectures, this observation does not isolate quaternion geometry as the sole cause.)

![Round 8 Strictly Causal Quantization](../results/r8_causal_quant.png)

---

## Bottom Line

1. **You can drop softmax and additive residual FFNs** and land within `0.028` nats of a matched vanilla-RoPE Llama-style baseline (`152.9` vs `148.7` ppl) using unit-quaternion updates and learned power-law attention.
2. **Don't skip controls:** our exciting `8×` extrapolation win against vanilla RoPE turned out to be mostly **learned distance decay**—which also made Llama `23.6` ppl stronger when we gave Llama the same bias.
3. **Where `SU(2)` showed a real advantage under strict controls:** under block-linear fake quantization (`20.6%` of params, zero leakage), `SU(2)` suffered worse post-hoc `W2A4` (`414.9` vs `206–263`) but roughly half the perplexity penalty in post-hoc `W4A4` (`+4.19` vs `+9.20` PPL) and paired `W2A4` QAT (`+5.2%` vs `+9.8%–12.3%`), while damping no-decay length blowup by ~3× (`+52%` vs `+158%`).
