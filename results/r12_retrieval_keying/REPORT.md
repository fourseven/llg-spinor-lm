# Round 12 · Retrieval Keying (`h₀` vs `h_mid` vs `h_L` vs Salience `W_mem` vs BM25/Lexical)

**A `3,074`-parameter Salience + Channel-Gated `W_mem` adapter over `[h₀ ; h_L]` on frozen `Qwen/Qwen3-0.6B` reached `100.0%` Top-1 on entity-paraphrase NIAH (`2K–16K`) and `79.2%–87.5%` Top-1 (`100.0%` Top-5) on strictly zero-lexical-overlap paraphrases where BM25 sits at `0.0%`, using `4×` less index RAM (`512 KB` vs `2,048 KB` at `16K`).** On R11's unsolved synthetic distant-binding task, a `578`-parameter `W_mem` adapter jumped from R11 3-Tier's `2.3%–4.7%` copy accuracy to **`100.0%` through `T = 4,096` (`16×` beyond training length)** and **`91.4%`** on overwrites.

**Honest skeptical-control caveat:** Where exact surface tokens exist—verbatim NIAH (`100%`), R11 synthetic token copy (`100%`), and temporal overwrites (`100%`)—**plain BM25 / lexical lookup wins outright at `~300×` lower prefill cost (`1–8 ms` vs `2,421 ms` at `16K`) and `3.5×` less RAM (`146 KB` vs `512 KB`).** Neural `W_mem` is strictly a complement to lexical search for semantic/paraphrase recall, not a free `$O(1)$` replacement—full causal document prefill still dominates end-to-end cost (`~2.4 s` for `16K` tokens on a T4).

---

## Track A · Resolving R11’s Distant-Binding Limit (`1.80M` Frozen R11 Models, `T = 256..4096`)

Both `llama_decay` and `llama_3tier` trained for `60 s` on `T = 256` (exact R11 generator & held-out fingerprint separation). Then `llama_decay` was frozen and a `578`-param (`3D+2`, `D=192`) `SalienceWMemAdapter` was fit in `28.95 s`. Partition-consistent Gibbs softmax (`tau = 0.06`, optional recency `+1.5`) was evaluated across `256` held-out examples (`128` single-copy + `128` 4-write overwrite) per length.

| Method | `T=256` Copy / OW | `T=512` Copy / OW | `T=1024` Copy / OW | `T=2048` Copy / OW | `T=4096` Copy / OW | Prefill @4K | Query @4K | Index RAM @4K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R11 `llama_decay` (base) | 5.5% / 8.6% | 5.5% / 8.6% | 6.2% / 6.2% | 1.6% / 2.3% | 7.8% / 3.1% | 39.1 ms | — | 0 KB |
| R11 `llama_3tier` (base) | **100.0%** / **100.0%** | 6.2% / **100.0%** | 4.7% / **100.0%** | 2.3% / 73.4% | 4.7% / 37.5% | 67.0 ms | — | 0 KB |
| **`lexical_exact` (control)** | **100.0%** / **100.0%** | **100.0%** / **100.0%** | **100.0%** / **100.0%** | **100.0%** / **100.0%** | **100.0%** / **100.0%** | **0.0 ms** | **0.02 ms** | **4.0 KB** |
| Frozen `h_L` cosine (+rec) | 1.6% / 2.3% | 3.1% / 3.1% | 3.1% / 3.9% | 5.5% / 5.5% | 1.6% / 8.6% | 39.7 ms | 0.20 ms | 383.6 KB |
| Frozen `h₀` cosine (rec=0) | 99.2% / 25.8% | 89.1% / 26.6% | 80.5% / 18.8% | 71.1% / 21.1% | 55.5% / 22.7% | 39.7 ms | 0.19 ms | 383.6 KB |
| Frozen `h₀` cosine (+rec) | 77.3% / 93.0% | 58.6% / 92.2% | 46.1% / 84.4% | 32.0% / 76.6% | 22.7% / 57.8% | 39.7 ms | 0.19 ms | 383.6 KB |
| **`W_mem` Salience (rec=0)** | **100.0%** / 30.5% | **100.0%** / 34.4% | **100.0%** / 35.9% | **100.0%** / 37.5% | **100.0%** / 37.5% | 39.7 ms | 0.43 ms | 255.8 KB |
| **`W_mem` Salience (+rec)** | **100.0%** / **94.5%** | **100.0%** / **86.7%** | **100.0%** / **96.1%** | **100.0%** / **89.1%** | **100.0%** / **91.4%** | 39.7 ms | 0.43 ms | 255.8 KB |

**Key Track A Mechanism Check:** `W_mem` spontaneously learned **`g_h0 = 2.489` vs `g_hL = 0.451` (`5.52×` preference for bare embeddings)**, confirming that final-layer `h_L` suffers severe contextual/positional drift for exact-ID lookup (`1.6%–8.6%`), while learned salience pooling over `h₀` suppresses boilerplate tokens (`[1, 2]`) and locks single-binding copy at `100.0%` through `16×` length extrapolation.

---

## Track B · Frozen Pretrained `Qwen/Qwen3-0.6B` (`D=1024`, Real Full-Document Causal Prefill `2K–16K`)

Clauses were concatenated and prefilled causally through frozen `Qwen/Qwen3-0.6B` (up to `8K` contiguous windows) so `h_mid` (Layer 14) and `h_L` (Layer 28) experience genuine long-context drift. Train (`48` entity facts + `24` zero-overlap pairs) and test (`24` disjoint entities + `24` disjoint zero-overlap pairs, verified `0` shared non-stopword tokens) have strictly zero overlap.

### 1. Zero-Lexical-Overlap Paraphrase NIAH (24 Unseen Pairs, 0 Shared Content Words)

| Arm | `2K` Top-1 / Top-5 | `4K` Top-1 / Top-5 | `8K` Top-1 / Top-5 | `16K` Top-1 / Top-5 | Prefill @16K | Query @16K | Index RAM @16K |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bm25_lexical` (control) | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | 6.8 ms | 0.23 ms | 148.0 KB |
| `h0_mean` (bare emb) | 66.7% / 95.8% | 66.7% / 95.8% | 66.7% / 95.8% | 66.7% / 95.8% | 2,323 ms | 44.2 ms | 2,048 KB |
| `hmid_mean` (Layer 14) | 0.0% / 12.5% | 0.0% / 12.5% | 0.0% / 12.5% | 0.0% / 12.5% | 2,323 ms | 44.2 ms | 2,048 KB |
| `hL_mean` (Layer 28) | 58.3% / 87.5% | 66.7% / 87.5% | 70.8% / 87.5% | 70.8% / 87.5% | 2,323 ms | 44.2 ms | 2,048 KB |
| **`wmem_unscaled` (`wd=0.04`)** | **83.3%** / **100.0%** | **83.3%** / **100.0%** | **87.5%** / **100.0%** | **79.2%** / **100.0%** | 2,323 ms | 44.2 ms | **512 KB** |
| **`wmem_scaled` (`wd=0.085`)** | **83.3%** / **100.0%** | **83.3%** / **100.0%** | **87.5%** / **100.0%** | **79.2%** / **100.0%** | 2,323 ms | 44.1 ms | **512 KB** |
| `wmem_h0_hmid` (`[h₀; h₁₄]`) | 45.8% / 66.7% | 45.8% / 62.5% | 45.8% / 62.5% | 45.8% / 58.3% | 2,323 ms | 44.2 ms | 512 KB |

### 2. Verbatim NIAH, Entity-Paraphrase NIAH, and 3-Step Temporal Overwrites (`Top-1`)

| Arm | Verbatim `16K` | Entity-Paraphrase `2K–16K` | Overwrite `4K` (rec=0.5) | Overwrite `8K` (rec=0.5) | Learned Gate Ratio (`g₁/g₂`) |
|---|---:|---:|---:|---:|---:|
| **`bm25_lexical`** | **100.0%** | 50.0% | **100.0%** | **100.0%** | — |
| `h0_mean` | **100.0%** | 62.5% | 58.3% | 58.3% | — |
| `hmid_mean` | 0.0% | 0.0% | 0.0% | 0.0% | — |
| `hL_mean` | 56.2% | 43.8%–62.5% | 0.0% | 8.3% | — |
| **`wmem_scaled` (`[h₀; h_L]`)** | **100.0%** | **100.0%** | 41.7% *(100% Top-5)* | 58.3% *(100% Top-5)* | **`0.85×`** (`g_h0=1.04, g_hL=1.23`) |
| `wmem_h0_hmid` (`[h₀; h₁₄]`) | 93.8% | 93.8% | **83.3%** *(100% Top-5)* | **83.3%** *(100% Top-5)* | **`4.28×`** (`g_h0=2.33, g_mid=0.54`) |

---

## Honest Takeaways

1. **Both bare (`h₀`) and contextual (`h_L`) representations matter on real English:** Unlike exact-ID synthetic copy (where `W_mem` suppressed `h_L` by `5.52×`), real zero-overlap paraphrases require `h_L` semantics (`g_h0 / g_hL = 0.85×`). Combining both inside a `3K`-param adapter beat every single-layer baseline (`+12.5` to `+20.8 pp` over `h₀`, `+8.4` to `+25.0 pp` over `h_L`) while shrinking index RAM `4×`.
2. **Mid-layer anisotropy warning on `Qwen3-0.6B`:** Raw mean-pooled Layer 14 collapsed to `0.0%` Top-1 across every benchmark (`wmem_h0_hmid` automatically down-weighted it `4.28×`). Do not assume mid-layer mean pooling works out of the box without outlier/sink removal.
3. **Hybrid BM25 + `W_mem` is the clear engineering winner (e.g., for `SpinorOptMem`):** Use BM25 for exact-token/overwrite hits (`100%` in `<1 ms`), backed by a `3K`-param `W_mem [h₀; h_L]` index (`100%` Top-5 on unseen paraphrases, `512 KB` per 1,024 clauses), without pretending neural prefill is free.

*Raw metrics:* [results/r12_retrieval_keying/main.json](main.json) · *Cost:* `0.14 CU` (`390 s` on Tesla T4).
