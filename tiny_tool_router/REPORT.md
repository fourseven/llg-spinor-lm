# Tiny Zero-CoT Tool Router (`330.9 MB` MLX 4-bit on Apple M1 Pro)

An ultra-tiny, Zero-CoT local tool-calling router trained on `Qwen/Qwen3-0.6B` with **mode-aware peak-entropy escalation** to local `Neutrino-2` (`4.84 GB`, 26.4B) or any OpenAI-compatible teacher.

![Overnight Summary](results/overnight_summary.png)

## 1. Headline Scorecard (Strict 0%-Tool-Set-Overlap `eval_tool_400`, Zero-CoT)

| Model / Arm | Disk Size | Easy | Medium | Hard Multi-Step | Abstain | **Overall AST** | **Tool Name** | Live M1 Pro Median Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stock `Qwen/Qwen3-0.6B` (FP16) | 1,192 MB | 71.0% | 50.0% | 76.0% | 46.0% | 60.75% | 75.50% | — |
| `Neutrino-2` 26.4B (`effort=none`, `eval60`) | 4,840 MB | 46.7% | 13.3% | 80.0% | 80.0% | 55.00% | 56.67% | `7,733 ms` |
| `Neutrino-2` 26.4B (`effort=low`, `eval60`) | 4,840 MB | 66.7% | 60.0% | 80.0% | 53.3% | 65.00% | 80.00% | `11,203 ms` |
| **Arm 1: `sft_lora` (FP16)** | 1,192 MB | **82.0%** | **71.0%** | 85.0% | **100.0%** | **84.50%** | 96.25% | — |
| **Arm 2: `dalembert_s2_loop` (FP16)** | 1,194 MB | 80.0% | 65.0% | **86.0%** | **100.0%** | 82.75% | **96.75%** | — |
| `sft_lora` + `Raw Sym INT4` (g128) | 296 MB | — | — | — | — | 56.50% | — | — |
| `sft_lora` + **`VF+FWHT INT4`** (g128) | 296 MB | — | — | — | — | **80.75%** *(+24.3 pp)* | — | — |
| **Deployed `MLX 4-bit` (g64, M1 Pro)** | **330.9 MB** | **74.0%** | **64.0%** | **86.0%** | **96.0%** | **80.00%** | **94.00%** | **`495 ms`** cold / **`242 ms`** warm (`25.3 ms` TTFT) |

### OOD Local Dev/CLI/Git Agent Benchmark (`local_agent_40`, Zero Dev Tools in Train)
* **`Neutrino-2` (`effort=low`, `4.84 GB`):** `62.5%` AST (`90.0%` Hard Multi-Step, `100%` Hard Name, `50%` Abstain) at **`5,596 ms/call`**.
* **Deployed `MLX 4-bit` (`330.9 MB`, zero dev-tool training):** `52.5%` AST (`85.0%` Tool Name, `100%` Medium Name, `60%` Abstain) at **`242.2 ms/call` warm (`25.3 ms` TTFT, `23.1×` faster)** — and `VF+FWHT INT4` reached **`65.0%`** AST (`+2.5 pp` over `Neutrino-2`).
* **OOD Error Detection on `<tool_call>` outputs:** `min_p` AUROC = **`0.9463`**, `mean_entropy` AUROC = **`0.9333`**, `max_entropy` AUROC = **`0.8815`**.

## 2. Three Key Scientific Findings From This Run

1. **Mode-Aware Peak-Entropy Escalation (`0.931` AUROC at Zero Extra Compute):**
   * Mixing plain-text abstentions and structured JSON `<tool_call>` tokens into a single entropy pool collapses error AUROC to `0.64` (because free-form English text naturally has higher entropy than rigid JSON syntax).
   * Separating modes and gating `<tool_call>` outputs on **peak token entropy (`max_entropy`)** jumps error AUROC to **`0.9312`** (`0.9338` `min_p`) on `eval_400` (`330.9 MB` MLX 4-bit):
     * `0%` escalation: `73.7%` tool AST (`80.0%` combined)
     * `20%` escalation (`max_ent > 0.825`): **`87.2%`** kept tool AST (**`90.2%`** combined local kept AST)
     * `30%` escalation (`max_ent > 0.638`): **`92.0%`** kept tool AST (**`93.3%`** combined local kept AST)
2. **Vierbein + Block-128 Walsh-Hadamard Delocalization Rescues 4-Bit `0.6B` Models (`+24.25 pp`):**
   * Naive symmetric group-128 `INT4` (`295.5 MB`) collapsed from `84.5% → 56.5%` AST.
   * Adding Fisher Vierbein activation scaling + Block-128 FWHT (`vf_int4`, `295.5 MB`) recovered **`80.75%`** AST (`+24.25 pp`, `95.6%` retention of FP16) and hit **`65.0%`** on OOD `local_agent_40`. Both raw and Vierbein 3-bit (`243 MB`) collapsed to `25–28%` without QAT/LDLQ, confirming **4-bit (`~300–350 MB`)** as the practical floor at `0.6B`.
3. **Controlled Audit of D'Alembert Cayley–Möbius $S^2$ Graft Inside an LLM:**
   * Arm 2 (`dalembert_s2_loop`, `0.56M`-param mid-layer Mars-v4 $S^2$ + DM chiral attention graft) achieved higher Tool Name (`96.75%` vs `96.25%`), Hard Multi-Step (`86.0%` vs `85.0%`), and OOD `local_agent_40` (`57.5%` vs `55.0%`), and D'Alembert adaptive halting cut graft ticks `6.0 → 3.99` (`eps=0.06`) with `0.00 pp` AST drop.
   * However, standard `sft_lora` won overall on `eval_tool_400` (`84.50%` vs `82.75%`) and merges cleanly into a zero-overhead standard MLX 4-bit checkpoint — so we deployed `sft_lora` as the default `mlx_model_4bit` artifact.

## 3. Live Apple M1 Pro Performance (`330.9 MB` MLX 4-bit + `<tools>` Prefix Cache)

* **Disk footprint:** `330.9 MB` (`14.6×` smaller than `Neutrino-2`'s `4.84 GB`)
* **Cold load time:** `0.532 s` (`63×` faster than `Neutrino-2`'s `33.4 s`)
* **Decode speed:** `175.9 tok/s` (`5.7 ms/tok`, `14.4×` faster than `Neutrino-2`'s `12.2 tok/s`)
* **Warm `<tools>` KV-prefix cache (`607` cached schema tokens, `20/20` bit-exact parity):**
  * Median TTFT: **`25.3 ms`** (down `9.95×` from `251.6 ms` cold)
  * Median full tool call: **`242.2 ms`** (`23.1×` faster than `Neutrino-2`'s `5,596 ms` on the exact same prompts)

## 4. Quick Start

```bash
cd /Users/mathew/Development/llg-spinor-lm/tiny_tool_router

# Standalone ultra-fast local routing (~25 ms warm TTFT, 331 MB on Metal)
.venv/bin/python router.py \
  --query "Read lines 10 to 50 of router.py" \
  --tools-json sample_tools.json

# With automatic high-entropy escalation to local Neutrino-2 (start `fermion serve neutrino-2 --port 8000` first)
.venv/bin/python router.py \
  --query "Find where compute_entropy is defined and read lines 1 to 60" \
  --tools-json sample_tools.json \
  --threshold 0.82 \
  --escalate-url http://127.0.0.1:8000/v1
```
