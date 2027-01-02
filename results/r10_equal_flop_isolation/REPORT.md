# Round 10 · A looped Euclidean control recovers almost all of Spin’s lead

**No convincing geometry advantage survived.** At 2,048 tokens, uncapped Spin beat looped Post-RMSNorm with learned decay by just **0.143 and 0.026 PPL**. That Euclidean control recovered **98.4% and 99.7%** of Round 9’s improvement over standard Llama. With approximately the same training time as eager Spin, longer Llama training won by **23.98 PPL** on seed 42. It finished 24 seconds sooner.

The practical choice at 1,500 steps is looped Post-RMSNorm with decay. It came within 0.15 PPL of eager Spin at 2,048 tokens while using about 359 seconds and 5.39 GiB. For a roughly 580-second budget, the best measured result was Llama trained for 2,530 steps. The evidence supports a wider shared loop with decay as a sufficient alternative to the spherical model. This design cannot separate the effects of width, weight sharing and normalization from one another.

## WikiText-103 fixed targets

Lower perplexity is better. Each column scores the same 80 spans of 256 next-token targets. The R9 rows come from [the archived metrics](../r9_cirno_spin_d1/metrics.json). All other rows are new Tesla T4 runs. All models have 28,959,050 parameters.

| Seed | Model | T=256 | 512 | 1,024 | 2,048 | Train s | Peak GiB |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 42 | Llama RoPE + decay · R9 | 132.47 | 124.33 | 124.33 | 124.33 | 347.74 | 5.07 |
| 42 | Looped Post-RMSNorm + decay | 122.29 | 115.48 | 115.49 | 115.49 | 358.89 | 5.39 |
| 42 | Uncapped Spin · R9 | 122.50 | 115.29 | 115.29 | 115.34 | 586.66 | 6.65 |
| 42 | Uncapped Spin, no key selectivity | 123.01 | 116.04 | 116.07 | 116.07 | 528.92 | 6.51 |
| 42 | Uncapped Spin, compiled update | 122.50 | 115.29 | 115.29 | 115.35 | 454.35 | 5.96 |
| 42 | **Llama + decay, 2,530 steps** | **98.52** | **91.37** | **91.36** | **91.36** | 562.46 | 5.07 |
| 43 | Llama RoPE + decay · R9 | 131.32 | 123.51 | 123.50 | 123.50 | 334.68 | 5.07 |
| 43 | Looped Post-RMSNorm + decay | 122.34 | 115.58 | 115.61 | 115.62 | 358.88 | 5.39 |
| 43 | Uncapped Spin · R9 | 122.82 | 115.55 | 115.56 | 115.59 | 572.50 | 6.65 |
| 43 | Uncapped Spin, no key selectivity | 122.57 | 115.61 | 115.62 | 115.62 | 529.16 | 6.51 |

![Absolute perplexity curves and paired differences for the two looped models](01_equal_flop_showdown.png)

## What the controls isolate

**A · Same dense computation.** Both loops apply three shared blocks twice, with width 288, six heads and SwiGLU width 1,920. Each visit has separate gains and six learned rates. The Euclidean model adds the Round 8 causal log bias −softplus(raw head rate) × lag to standard RoPE attention. Both loops start with identical parameter tensors. Uncapped Spin uses Möbius updates, different gain placement, unit-normalized queries and keys, Haar scaling and key-dependent rates. The contrast measures that package. It cannot attribute a small remaining difference to the Möbius update alone.

At 2,048 tokens Spin won **42/80 and 41/80** paired spans. Its mean cross-entropy advantage was 0.001236 and 0.000221 nats per token. Leaving out one span at a time kept Spin ahead in 80/80 and 59/80 comparisons. At 256 tokens Post-RMSNorm won both seeds by 0.216 and 0.475 PPL. The recovery percentages above divide the PPL reduction from Llama to Post-RMSNorm by the reduction from Llama to Spin, separately per seed.

**B · Key selectivity.** Disabling only the key multiplier retained the uncapped sphere, Haar scaling and learned per-head rates. Selectivity helped by 0.722 and 0.033 PPL at 2,048, winning 44/80 and 45/80 spans. Without it, Spin trailed Post-RMSNorm by 0.579 and 0.008 PPL. The small selective gain varied by seed and cost roughly 43–58 seconds relative to the new runs. The two starts share all data, and Round 9 selected its uncapped model after seeing seed 42. These are descriptive comparisons on validation data.

**C · Similar elapsed time.** Before training we chose 2,530 steps from 1,500 × 586.66 / 347.74, rounded to tens. The six independent Llama blocks use SwiGLU width 768. The original 100-step warmup is followed by cosine decay over the longer horizon. Llama processed 20,725,760 sampled tokens versus 12,288,000, drawing additional batches from the same training pool. It used 4.1% less time and won **80/80 spans** at 2,048. The result measures how to spend a time budget. Llama had more draws, a longer schedule and 30.7% more total dense linear work. It ran on one seed and the time target was the archived eager model.

**Bonus · Compiled training.** Compiling only the Möbius step with `torch.compile(fullgraph=True)` reduced seed-42 training time by **22.6%** including first-call compilation. Evaluation stayed eager. At 2,048 tokens PPL changed from 115.34449 to 115.34615 (+0.00166). The time ratio to 1,500-step Llama fell from **1.69× to 1.31×**. Compiled Spin still took 26.6% longer than the matched Post-RMSNorm control. We did not run a Llama schedule targeting the shorter compiled clock.

![Seed-42 training-time and dense linear FLOP frontiers](02_geometry_vs_compute_pareto.png)

## Counting work and checking parity

- **Dense linear FLOPs.** One forward multiply-add and two backward multiply-adds give six FLOPs per applied weight per sampled token. With width D, hidden width F and vocabulary V, the estimate per token is `6 × [6 × (4D² + 3DF) + D × (V + 128 + D + 2)]`. This counts all six block visits, tied vocabulary readout and three-tier memory projections. Forward hooks verify the counts. The blocks alone cost twice as much in the loop, or **1.29×** with shared readout and memory included. The 1,500-step budgets are 1.516 and 1.957 × 10¹⁵ FLOPs. Longer Llama uses 2.558 × 10¹⁵. Attention products, memory mixing, lookup/copy, nonlinear updates, optimizer and validation are excluded. Equal linear FLOPs do not imply equal kernel costs.
- **Data.** Round 9’s loader tokenized nonblank WikiText-103 raw rows with GPT-2 BPE. SHA-256 matched both R9 stages for 15,000,116 train and 247,289 validation tokens, all original training starts and validation batch indices. All 80 evaluation endpoints, the configuration and seed labels matched. The longer stream uses data seed 12345 and a byte-identical 1,500-batch prefix. Its first 102 training losses match the saved seed-42 Llama exactly. All training used batches of 32 × 256.
- **Clocks.** Tesla T4, PyTorch 2.14.1+cu130, CUDA 13.0, Triton 3.8.0, FP16 autocast with GradScaler and FP32 state. The training clock includes scheduled validation and excludes setup and the final evaluation sweep. Full model wall times and peak allocated bytes include the sweep. Llama skipped AMP updates at zero-based steps 36 and 42. No looped run skipped a step. Separate VM clocks are subject to hardware and runtime variation.
- **Cost.** One T4 at 1.32 CU/hour for about 49 min 42 s including setup and teardown. Rounded balances went from 166.22 to 165.36 after the five main runs and 165.14 after the bonus and release, a **1.08 CU** decrease. These are account snapshots. Colab reported zero sessions, zero assignments and 0.00 CU/hour after teardown.

## Reproduction

[Metrics](metrics.json) include the four archived runs, the new [main](main.json) and [compiled](bonus.json) measurements, paired differences, all 80 span losses per context, step traces and [usage snapshots](usage.jsonl). Rebuild from the repository root with the experiment dependencies and pytest installed.

```bash
python -m pytest -q experiments/r9_cirno_spin_d1 experiments/r10_equal_flop_isolation
python -m experiments.r10_equal_flop_isolation.collect
python -m experiments.r10_equal_flop_isolation.figures
```

For a fresh paid run, archive the Round 10 raw files first and run [colab.py](../../experiments/r10_equal_flop_isolation/colab.py) from the repository root. The launcher stages only the listed files, checks the budget before the bonus and stops its own session on exit.
