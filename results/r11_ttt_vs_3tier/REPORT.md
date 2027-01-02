# Round 11 · Three-tier memory beat both online fast-weight models

**On WikiText-103 at 2,048 tokens, three-tier memory beat TTT-MLP by 11.575 PPL on seed 42 and 12.545 on seed 43.** At equal training time, three-tier memory scored **101.076** against **121.100** for TTT-Linear and **122.236** for TTT-MLP. Even plain learned-decay Llama scored **108.030**. For this model size, implementation and T4 budget, I would choose three-tier memory.

The synthetic result has a sharp limit. Three-tier memory recalled the latest value in 182 of 256 overwrite cases at 2,048 tokens. Both TTT models got 8 correct. **No model reliably recovered a single distant binding beyond the training length.** Distance to the answer explains much of the apparent difference between the two tasks.

## A · Fixed training tokens

All runs below trained for 1,500 batches of 32 × 256, or 12,288,000 sampled tokens. All models have **28,980,516 trainable parameters**, including tied embeddings, learned initial fast weights and every hash entry where applicable. Lower perplexity is better. The four columns score the same 20,480 validation targets. Rates count sampled tokens, including batches on which the gradient scaler skipped an update.

| Seed | Model | PPL 256 | 512 | 1,024 | 2,048 | Train s | Tokens/s |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 42 | Decay | 125.248 | 120.942 | 120.914 | 120.914 | 362.159 | 33,929.8 |
| 42 | **3-Tier** | **118.232** | **110.683** | **110.661** | **110.661** | 376.832 | 32,608.7 |
| 42 | TTT-Linear | 124.978 | 120.932 | 121.980 | 122.565 | 405.232 | 30,323.3 |
| 42 | TTT-MLP | 125.059 | 120.838 | 121.480 | 122.236 | 438.375 | 28,030.8 |
| 43 | Decay | 124.911 | 120.754 | 120.777 | 120.777 | 361.647 | 33,977.9 |
| 43 | **3-Tier** | **118.239** | **110.633** | **110.639** | **110.639** | 377.142 | 32,581.9 |
| 43 | TTT-MLP | 126.551 | 122.435 | 122.804 | 123.184 | 451.539 | 27,213.6 |

Both TTT variants narrowly beat Decay at 256 and 512 on seed 42. That edge vanished on seed 43 for MLP. On seed 42, increasing context from 512 to 2,048 worsened MLP by 1.398 and Linear by 1.633 PPL. Decay and 3-Tier changed by less than 0.03 each. **Most of 3-Tier's gain was already visible at 512 tokens.**

MLP won 27/80 paired spans against 3-Tier on seed 42 and 26/80 on seed 43 at 2,048. Paired resampling of the 80 spans gave 95% percentile intervals of [7.22, 16.75] and [7.73, 18.26] PPL for MLP minus 3-Tier. These 10,000 resamples describe validation-span variation conditional on each fitted model. They cannot measure training-seed uncertainty. The two seeds share the data stream and targets. We chose MLP for replication by the lower seed-42 TTT validation PPL at 2,048.

![WikiText curves and two-seed table](01_wikitext_extrapolation.png)

## A · Equal training time

The slower TTT training run set the seed-42 target of **438.374995 s**. The trainer checked elapsed time after each synchronized optimizer step. The maximum overrun was **0.226412 s (0.052%)**. All four rows use the same parameter count. Extra steps draw the next batches from the same sampling stream.

| Model | Steps | Tokens | Train s | Extra s vs target | Tokens/s | PPL 256 | 512 | 1,024 | 2,048 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Decay | 1,826 | 14,958,592 | 438.407724 | 0.032729 | 34,120.3 | 112.252 | 108.061 | 108.030 | 108.030 |
| **3-Tier** | 1,751 | 14,344,192 | 438.601407 | 0.226412 | 32,704.4 | **108.290** | **101.105** | **101.076** | **101.076** |
| TTT-Linear | 1,625 | 13,312,000 | 438.555016 | 0.180021 | 30,354.2 | 123.280 | 119.375 | 120.490 | 121.100 |
| TTT-MLP | 1,500 | 12,288,000 | 438.374995 | 0 | 28,030.8 | 125.059 | 120.838 | 121.480 | 122.236 |

Both controls restarted from seed 42 with 100 warmup steps followed by cosine decay over the remaining time. MLP is the original 1,500-step run. Linear resumed its 1,500-step checkpoint with optimizer and scaler state for 125 steps at the 10% learning-rate floor. **Linear did not receive a fresh extended cosine schedule**, which may understate its time-matched result. MLP's 21.161 PPL deficit to 3-Tier does not depend on that choice. MLP beat time-matched 3-Tier on only 4/80 spans and Decay on 2/80. Time matching ran on one seed. Hardware throughput and the eager Python implementation affect the ranking.

The training clock includes batch preparation, optimizer work, synchronization and 20 validation batches at steps 0, 500, 1,000 and 1,500. It excludes model setup, saving and restoring checkpoints and the final context sweep. The resumed clock adds the measured first segment. Parameter parity does not equalize FLOPs, optimizer steps or the number of examples within a time budget.

![T4 training time against perplexity](03_pareto_wallclock_vs_ppl.png)

## B · Held-out state tracking and copy

Each small model has **1,795,800 parameters**, four width-192 layers and six heads. It trained on mixed 256-token sequences for 60 seconds, with one supervised final query per sequence. All cells give **correct answers out of 256**. Accuracy is the count divided by 256. The figure shows percentages. Uniform guessing among the 32 possible values gives 8/256 in expectation. The model predicts over all 128 vocabulary entries.

| Task | Model | 256 | 512 | 1,024 | 2,048 |
|:---|:---|---:|---:|---:|---:|
| B1 · Single write | Decay | 6 | 12 | 5 | 9 |
| | 3-Tier | 256 | 4 | 12 | 12 |
| | TTT-Linear | 8 | 13 | 8 | 6 |
| | TTT-MLP | 6 | 7 | 5 | 9 |
| B2 · Latest of four | Decay | 24 | 16 | 10 | 13 |
| | 3-Tier | 256 | 256 | 256 | 182 |
| | TTT-Linear | 16 | 15 | 16 | 8 |
| | TTT-MLP | 27 | 8 | 9 | 8 |

| Model | Train s | Steps | Queries seen | Tokens/s |
|:---|---:|---:|---:|---:|
| Decay | 60.010391 | 1,891 | 60,512 | 258,139.8 |
| 3-Tier | 60.032251 | 1,612 | 51,584 | 219,973.5 |
| TTT-Linear | 60.071723 | 844 | 27,008 | 115,096.5 |
| TTT-MLP | 60.017793 | 604 | 19,328 | 82,441.7 |

Each sequence contains four-token write records, followed by a terminal query ending in a repeated marker and the queried key. Distractors use the other 31 keys. The target key occurs once in the first quarter for B1. For B2 it occurs once per quarter with four distinct values. The query asks for the last one. No target write occurs in the read chunk. An independent deterministic test stream supplies 2,048 unique sequences, shared by all models. Full-sequence hashes exclude overlap with every training batch. Keys and possible values deliberately recur across splits.

**Distance confounds the task comparison.** At 2,048, 3-Tier got 126/126 B2 answers right when the last value lay within 256 tokens of the query, 53/62 at 257–384 tokens and only 3/68 at 385–512 tokens. In B1 at length 512, every value lay 385–512 tokens away and it got 4/256. Only six of the 74 B2 errors at 2,048 returned an obsolete value. Recency-weighted suffix matching can solve B2 without learning a general state machine. The evidence does not isolate overwrite ability at matched distances. B ran on one seed with fewer training examples for slower variants. The task strongly favors exact suffix matching, and the TTT loss reconstructs latent vectors without an explicit key-to-next-token write rule.

![Single-write and overwrite accuracies](02_entity_tracking_vs_copy.png)

## What was matched and what changed

- **Baseline discrepancy.** The archived Round 10 builder imports width **288** from Round 9 and leaves Round 8's three-tier memory enabled. Its 28,959,050-parameter model cannot simultaneously be width 384 and memory-free. This experiment uses the requested **width 384, six layers, no sidecar** for Decay, reusing the actual Round 8 learned-decay Llama blocks, RoPE, RMSNorm and tied vocabulary readout. The difference from the archived count is 21,466 parameters. No archived model score enters these tables.
- **Parameter allocation.** We traded SwiGLU neurons for each sidecar. In model order Decay, 3-Tier, Linear, MLP the six widths are 888×6, [632×2, 624×4], [824×4, 816×2] and [824, 816×5]. The small widths are 512×4, [456, 448×3], [480×3, 472] and [480, 472×3]. Each sidecar sits after the final block. Different allocations and random initialization streams make this a model-level comparison.
- **3-Tier.** Round 6's eight normalized causal glial EMA groups use eight explicit trainable rates. Bigram and trigram hashes use modulo indexing into 63,389 × 26 trainable entries on WikiText or 3,869 × 26 on synthetic data. The original 65,536 × 128 table alone would exceed the available feed-forward budget. The copy path uses Round 8's learned suffix scores and recency gate. Only matches ending at j strictly before the query can contribute token j+1. We used Round 8's duplicate aggregation for WikiText and equivalent dense scatter for B. There is no component ablation to identify which tier caused the WikiText gain.
- **TTT.** Per-example weights reset to learned initial matrices. Each 16-token chunk reads the preceding state. After reading, a simultaneous analytic gradient step on the mean of per-token weighted squared errors between LayerNorm of the key prediction and the projected value prepares the next state. Learned token/head rates are 0.04 × sigmoid of an input projection. The old weights are multiplied by the product of per-token retention factors of 1 − 0.005 × sigmoid of a separate projection. Linear uses a 48 × 48 matrix per head. MLP uses a residual 48 → 72 → 48 GELU network with output LayerNorm. Small variants use three 32-wide heads and MLP hidden width 64. Outer gradients flow through the FP32 update. Results apply to this single sidecar, chunk delay and untuned hyperparameters.
- **Data and scoring.** The unchanged Round 9 loader reads nonblank Salesforce WikiText-103 raw rows using GPT-2 BPE. SHA-256 digests matched the archived 15,000,116 train and 247,289 validation tokens, the first 1,500 training batches and validation indices. All 80 endpoints matched. Data seed 12345 is independent of model seed. At every context length the score is the exponential of mean next-token cross-entropy on each window's final 256 targets, pooled over 80 equal spans.
- **Optimization.** Tesla T4, PyTorch 2.14.1+cu130, CUDA 13.0, FP16 autocast and GradScaler. AdamW uses betas (0.9, 0.95), clipping at 1, 0.0006 base LR and 0.1 weight decay. Hash embeddings use 0.0018 and zero decay. Fixed-step runs warm up for 100 steps and cosine-anneal to 10%. B multiplies elapsed-time cosine decay by a 50-step warmup. Only 3-Tier skipped updates due to nonfinite gradient norms, at zero-based steps 37 and 41 for both seed-42 WikiText schedules, 29 and 39 for seed 43, and 24 and 32 for B.

## Audit and reproduction

The [20 preflight tests](preflight.txt) passed before Colab. The [22 postflight tests](postflight.txt) include additional state-reset and previous-chunk checks. CPU FP32 tests perturb single tokens and whole suffixes, including within and across chunks, and require earlier logits to change by less than 1e-5. Both inner updates match independent autograd steps within 1e-5. Local collection recomputed all 40 perplexities from 3,200 span losses and all 32 synthetic counts from 8,192 predictions. All three PNGs were inspected for text overlap and clipping.

One T4 ran within a 69 min 02 s measurement interval. [Usage snapshots](usage.jsonl) show **1.52 CU spent**. The balance went from 165.14 to 163.73 at release, then settled at 163.62. Elapsed time at 1.32 CU/hour estimates **1.519 CU**, including setup and teardown. Both figures are below 2 CU. The CLI confirmed no active sessions, zero assignments and 0.00 CU/hour after release. No paid AI API calls were made.

[Audited metrics](metrics.json) include exact unrounded scores, step traces, predictions, distance bins, paired comparisons, the raw file digest and billing snapshots. See the [raw download](main.json), [run log](colab.log) and [source](../../experiments/r11_ttt_vs_3tier/). From the repository root with the experiment dependencies and pytest installed, run the following to check the implementation and regenerate the local analysis.

```bash
python -m pytest -q experiments/r11_ttt_vs_3tier/tests
python -m experiments.r11_ttt_vs_3tier.collect
python -m experiments.r11_ttt_vs_3tier.figures
```

For a fresh paid run, archive the output directory and invoke [colab.py](../../experiments/r11_ttt_vs_3tier/colab.py) from the repository root. Time-limited step counts depend on the VM. Only measurement files were downloaded. Model checkpoints were temporary on the released VM.
