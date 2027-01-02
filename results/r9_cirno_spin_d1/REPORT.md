# Round 9 · When does a spherical update help a language model?

**The uncapped looped model beat the Round 8 decay control at all four context lengths on both initialization seeds.** At 2,048 tokens it scored 115.34 and 115.59 PPL, against 124.33 and 123.50 for Llama with learned decay. The complete model with the Zeeman cap lost both comparisons. Uncapped training took 587 and 573 seconds, versus 348 and 335 seconds for the control. These are wins at matched parameter count and sampled tokens. The extra computation matters.

**The cap solved a different problem.** In 16 tied attention-only steps on TinyShakespeare, uncapped Möbius collapsed to rank 1.00. The cap kept final rank at 84.71 and reduced character PPL from 28.54 to 9.04. With six attention and six SwiGLU updates on WikiText, removing it improved PPL by over 13 points on seed 42 at both endpoints.

This is an experimental interpretation of the three primitives in the brief. I could not independently verify the December preprint's equations. The formulas below specify exactly what was tested. No claim of priority or exact paper replication follows from this study.

## 9C · What beats Round 8 on real text?

Each row is a new T4 run. PPL is exp(mean cross-entropy) on the **same 20,480 next-token predictions** in every column. Lower is better. The training clock includes scheduled validation and excludes the final sweep. Peak memory is the maximum allocated by PyTorch over the run, in GiB.

| Seed | Model | T=256 | 512 | 1,024 | 2,048 | Train s | Peak GiB | AMP skips |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 42 | Llama RoPE | 154.67 | 174.31 | 262.80 | 403.57 | 345 | 5.07 | 2 |
| 42 | Llama RoPE + decay | 132.47 | 124.33 | 124.33 | 124.33 | 348 | 5.07 | 2 |
| 42 | Looped Post-RMSNorm + RoPE | 125.26 | 138.56 | 181.98 | 252.41 | 377 | 5.38 | 0 |
| 42 | Full spin | 136.03 | 128.60 | 128.65 | 128.72 | 660 | 7.07 | 0 |
| 42 | Without key selectivity | 135.70 | 128.37 | 128.39 | 128.39 | 630 | 6.93 | 0 |
| 42 | **Without cap** | **122.50** | **115.29** | **115.29** | **115.34** | 587 | 6.65 | 0 |
| 42 | Without Haar scaling | 147.08 | 139.51 | 140.03 | 140.97 | 661 | 7.07 | 0 |
| 43 | Llama RoPE + decay | 131.32 | 123.51 | 123.50 | 123.50 | 335 | 5.07 | 2 |
| 43 | Full spin | 136.97 | 129.46 | 129.50 | 129.53 | 647 | 7.07 | 0 |
| 43 | **Without cap** | **122.82** | **115.55** | **115.56** | **115.59** | 573 | 6.65 | 0 |

At 2,048 the uncapped model reduced mean cross-entropy relative to decay by 0.075 and 0.066 nats per token, winning 72/80 and 67/80 paired spans. At 256 it won 71/80 and 66/80. On Round 8's separate 35-batch validation grid at 256, the same comparison was 121.04 vs 129.41 and 121.26 vs 129.48. The [archived Round 8 result](../r8_results.json) was 132.43 → 124.30 on fixed targets with decay, close to the fresh seed-42 control.

![Fixed target PPL curves](03_lm_extrapolation_ablation.png)

### What survived the component tests?

- **Haar scaling helped with globally normalized queries and keys.** Replacing it with the conventional multiplier raised seed-42 PPL by 11.06 at 256 and 12.26 at 2,048. The conventional scale on these small dot products suppresses content information. Ordinary Llama uses different query and key magnitudes.
- **Key selectivity showed no clear benefit.** Removing it retained learned decay and improved PPL by just 0.32 and 0.33. Only the capped architecture received this ablation. The uncapped winner still uses selectivity.
- **The cap hurt this WikiText architecture.** It tethers every state to its original token direction. The cost could reflect restricted mixing, the chosen radius or the particular restoring rule. Those mechanisms were not independently varied.
- **Learned decay remains a strong control.** Adding it to vanilla Llama cut seed-42 PPL from 403.57 to 124.33 at 2,048. The looped Post-RMSNorm control beat decay at 256 and lost at every longer length. Flat performance beyond 512 shows resistance to extra context. It gives little evidence that the model uses information 2,048 positions away.

![Paired component deltas](04_component_ablation.png)

### Matching and data

The [runner](../../experiments/r9_cirno_spin_d1/language.py) imports the original [Round 8](../../experiments/r8_controlled_ablation.py) Llama, rotary tables, SwiGLU and three-tier memory. Each model uses GPT-2 BPE (50,257 entries), tied input/output weights, width 288, six heads, six attention visits, and identical memory initialization for a given seed. The two RoPE-only models have 28,959,014 parameters. All decay models have **28,959,050**, including 36 learned rates. No filler parameters are counted.

Llama uses six independent blocks with hidden width 768. Both loop architectures visit three blocks twice, sharing projection and MLP matrices across passes and retaining separate channel gains and, where used, rates for each visit. Hidden width 1,920 makes the three sets of dense weights equal in size to Llama's six. Each loop pass therefore reads the equivalent of all six Llama blocks' dense weights. The block linear multiply-add count is twice Llama's per token. Memory, attention score work and the vocabulary projection do not double in that way. The Post-RMSNorm model places a learned RMS normalization after each residual addition. The spin models replace both residual updates with the sphere step, using field scale 3/√D, dt 0.35, unit precession and damping. The initial embedding is normalized once. The state is scaled by √D before projections and memory.

The Salesforce WikiText-103 raw v1 train and validation splits were tokenized row by row using GPT-2 encode_ordinary, skipping blank lines, with no inserted separators. Training stopped at the first full row reaching 15 million BPE tokens (15,000,116). Validation contained 247,289. CPU RNG seed 12345 generated the shared 1,500 × 32 offsets. Each sampled sequence contained 256 input tokens, for 12,288,000 sampled tokens per model. The 80 target windows end at 2,048 + i × floor((Nval − 2,050)/80), i = 0…79, exclusive for inputs. Only the last 256 predictions per window contribute. Evaluation batch sizes were 16, 8, 4 and 2. The raw file retains span losses, offsets for the target ends, and hashes of token arrays and sampled training and validation indices.

AdamW used betas 0.9/0.95, LR 0.0006, weight decay 0.1, hash-table LR 0.0018 with zero decay, 100-step linear warmup, cosine to 10%, global clip 1 and FP16 AMP. Validation ran on the first 20 of the 35 fixed batches at steps 0, 500, 1,000 and 1,500. The same 35-batch grid was scored in full at the end. AMP skips consumed sampled batches and advanced the schedule as in Round 8. The raw arrays mark nonfinite pre-clip norms as null.

## 9B · Collapse across 16 steps

The [depth experiment](../../experiments/r9_cirno_spin_d1/depth.py) uses the original [Round 2 utilities](../../experiments/r2_common.py) for the TinyShakespeare character split and midpoint LLG update. All models have learned token and absolute position embeddings, attention only, width 192, four heads and a final LayerNorm. Tied means one complete block applied 16 times. Untied means 16 different blocks. Each uses seed 42, 700 batches of 64 × 128, AdamW at 0.0012 with cosine to 10%, weight decay 0.01 and clip 1. The first 90% of characters train the models. Data seed 12345 fixes the same starts for each model, including 20 held-out validation batches and a 16-window probe. This removes model-dependent sampling differences from the original Round 2B script.

| Sharing | Update | Params | Minimum rank | Final rank | Final cosine | Character PPL |
|:---|:---|---:|---:|---:|---:|---:|
| Tied | Post-RMSNorm | 197,568 | 1.00 | 1.00 | 1.000 | 28.54 |
| Tied | S² strong LLG | 197,696 | 65.00 | 65.00 | 0.434 | 9.72 |
| Tied | Möbius | 197,376 | 1.00 | 1.00 | 1.000 | 28.54 |
| Tied | Möbius + cap | 197,376 | 81.39 | 84.71 | 0.226 | **9.04** |
| Untied | Post-RMSNorm | 2,412,288 | 1.02 | 1.76 | 0.977 | 28.17 |
| Untied | S² strong LLG | 2,414,336 | 61.97 | 82.10 | 0.154 | **7.28** |
| Untied | Möbius | 2,409,216 | 1.00 | 1.00 | 1.000 | 28.54 |
| Untied | Möbius + cap | 2,409,216 | 82.58 | 82.58 | 0.151 | 7.55 |

Effective rank is the exponential of the entropy of normalized singular values of each uncentered token-by-channel matrix, averaged across probe windows. Cosine excludes the diagonal. Gradient curves show the L2 norm of the derivative of mean validation CE with respect to each state at the final checkpoint. The raw data also contain every training step's pre-clip parameter gradient norm. State scales differ between architectures, so gradient magnitudes are most informative within a trace. The anchor creates a direct gradient path to the input.

![Rank, cosine and state gradients](02_rank_collapse_looped.png)

## 9A · Numerical identity and speed

In [spin_d1.py](../../llg_spinor/spin_d1.py), a Cayley rotation produces y. In three dimensions it uses the cross-product generator of the field H. At higher D it rotates disjoint coordinate pairs using half-angle tangents dt × γ × Hᵢ/2. Set v = dt × damping × H/2 and b = v/(1 + v·v). Then ‖b‖ ≤ 1/2. The boost is

    B_b(y) = ((1 − b·b)y + 2(1 + y·b)b) / (1 + b·b + 2y·b).

For unit y the squared numerator norm equals the squared denominator. The implementation evaluates the algebraically identical increment to reduce rounding. No output normalization or square root occurs in the update. The rotation and boost represent a sphere action of Spin⁺(D,1) for a frozen field. At D=3 its derivative at zero is γ H×x − λ x×(x×H). A centered difference at dt = ±10⁻⁶, γ = 1.5 and λ = 0.7 gave maximum absolute error 7.49×10⁻¹¹. This verifies the LLG generator. Finite steps differ from the Round 2 midpoint discretization and the exact continuous-time flow.

Worst absolute norm error over every step of 32 independent trajectories, 100 consecutive steps, independent normalized Gaussian fields, dt 0.1, seed 42, T4 eager execution follows.

| D | FP64 | FP32 |
|---:|---:|---:|
| 3 | 1.89e−15 | 1.55e−6 |
| 64 | 3.33e−16 | 1.19e−7 |
| 256 | 2.22e−16 | 1.19e−7 |
| 512 | 2.22e−16 | 1.19e−7 |

The isolated FP32 benchmark measures gradients for state and field on 32 × 256 × 288 values. SU(2) uses 72 quaternions per token. CUDA events timed seven groups of 50 calls after ten warmups. Peak MiB subtract live allocations before each measurement.

| Update | Median forward + backward ms | Extra peak MiB |
|:---|---:|---:|
| Post-RMSNorm | 0.364 | 27.0 |
| Triton SU(2) | 1.691 | 27.0 |
| Möbius eager | 7.652 | 121.6 |
| Möbius torch.compile | 0.757 | 45.0 |

Compiled vs eager maximum absolute differences were 2.98e−8 for output, 4.77e−7 for state gradient and 4.17e−7 for field gradient. Compiling the step improved latency but used more memory than both controls. The benchmark excludes the cap, field network, attention and compilation startup. Training used eager sphere updates.

![Norm drift and isolated update costs](01_norm_and_speed.png)

### Specific choices for the two other primitives

**ε-Loxo-Rel.** For causal lag ℓ ≥ 0 the phase is rotary with base 10,000 and the radial multiplier is exp(−rⱼℓ). The positive rate is softplus(raw head decay) times ε + (2 − 2ε) sigmoid(sⱼ), with ε = 0.001 and sⱼ equal to √heads times the sum of that head's globally normalized key coordinates. Turning selectivity off sets the multiplier on the base rate to one. For each fixed key the complex factor exp((−rⱼ + iω)ℓ) has modulus at most one. Smoothness refers to nonnegative lag and parameters. Future positions are masked separately. RoPE acts on queries and keys and the radial term enters as a log-weight bias, so this is a softmax implementation of phase and retention. The Haar scale D/√48 gives unit-order score variance under independent isotropic unit vectors. It does not assume trained keys are actually Haar distributed.

**Zeeman cap.** For the unit input anchor a, use stereographic t = (x − (a·x)a)/(1 + a·x). Outside radius R = 0.5, apply the axial dilation t ↦ 2t/(1 + ‖t‖²/R²) and invert the chart. Its radius is bounded by R, so a·x ≥ 0.6 after each application in exact arithmetic. This bounds Zeeman energy 1 − a·x. Inside the radius the state is unchanged. The restoring rule is state-dependent and piecewise, and can map very distant states back close to the anchor. It cannot guarantee rank for arbitrary inputs, including identical anchors.

## Self-Audit / Confounds & Limitations

1. **The winning comparison changes several factors.** The uncapped loop has more dense computation, a wider MLP, shared weights, different residual dynamics and different attention. The Post-RMSNorm control lacks learned decay. A looped Post-RMSNorm + decay control with the same MLP and a matched-time Llama would help isolate geometry. This study provides no equal-FLOP or equal-time win.
2. **Selection and uncertainty.** The original key pair was full spin vs decay. I added uncapped spin to seed 43 after observing seed 42. The seeds vary initialization while sharing training samples and validation targets. All other ablations and depth runs have one seed. Paired span counts are descriptive. No independent test split, significance claim or hyperparameter search is involved.
3. **Scope of the cap result.** The character and BPE runs differ in depth, data, positional encoding, memory, field generation and loop structure. The cap helped one regime and hurt the other. The norm test samples a finite field distribution at dt 0.1. Learned LM steps use dt 0.35. The test does not certify arbitrary field histories, depths or reduced precision.
4. **Numerical history.** A direct quotient implementation initially reached 2.37e−5 FP32 drift locally at D=3. Rewriting it in increment form passed the same test before GPU training. Input initialization, query/key normalization, diagnostics and the common readout still use norms. The square-root-free claim applies to the Möbius update.
5. **Reproducibility and cost.** Tesla T4, PyTorch 2.14.1+cu130, CUDA 13.0, Triton 3.8.0. The first VM timed out after 600 seconds without streamed output. Four completed tied runs and 9A were recovered from a checkpoint. The remaining depth runs restarted with streaming. A simultaneous allocation request was refused and allocated no VM. Retained stage clocks total 6,126.84 seconds (102.11 minutes), excluding setup and discarded work. The first allocation through last teardown spanned approximately 108 minutes. The CLI showed 1.32 CU/hour while active. Rounded account snapshots went from 168.44 to 166.33 CU, a **2.11 CU balance decrease**. Account snapshots are not an itemized invoice. All sessions were released and the CLI confirmed zero active assignments.

## Reproduction and raw records

[metrics.json](metrics.json) combines the [depth and numerical record](ab.json), [primary LM record](c.json) and [second seed](extra.json). The arrays contain measured values only. The plots use the observed points, with cumulative maxima explicitly labeled in the drift panels. From the repository root, with the experiment dependencies and pytest installed, run the following to verify the retained data and regenerate charts.

```bash
python -m pytest -q experiments/r9_cirno_spin_d1
python -m experiments.r9_cirno_spin_d1.collect --balances 168.44 168.26 168.20 166.85 166.33
python -m experiments.r9_cirno_spin_d1.figures
```

For new GPU runs use the [Colab launcher](../../experiments/r9_cirno_spin_d1/colab.sh) with stages `ab`, `c`, then `extra` in a clean output directory. The launcher resumes existing ab results, streams progress, downloads metrics and stops its own VM. Record fresh account balances for new work. The launcher defaults to the local Colab CLI path and accepts a COLAB environment override.
