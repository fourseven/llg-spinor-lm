"""
Tier 2.2 (Exp 6): Controlled Audit of SpinorMind's Fluctuation-Dissipation Hallucination
Susceptibility Probe (chi_FD, exp33c) on Pretrained Qwen/Qwen2.5-1.5B-Instruct.

Tests 300 real TriviaQA factual questions (3.3x larger than SpinorMind's 90-QA probe) with
1,000-resample bootstrap 95% CIs, comparing:
  1. `one_minus_min_p` : 1 - min token probability across generated answer
  2. `mean_nll`        : Mean negative log-likelihood of generated answer
  3. `mean_entropy`    : Mean Shannon entropy of next-token distribution
  4. `chi_fd_L6`       : Early-layer (L=6) thermal perturbation KL susceptibility KL(p_clean || p_noisy)
  5. `chi_fd_L14`      : Mid-layer (L=14) thermal perturbation KL susceptibility
  6. `chi_fd_L21`      : Deep-layer (L=21) thermal perturbation KL susceptibility
  7. `combo_ent_fd`    : Rank-average of mean_entropy + chi_fd_L14

Evaluates AUROC on BOTH:
  - All 300 questions
  - High-confidence subset (min_p >= 0.35 and min_p >= 0.50 — where silent hallucinations live!)
"""

import json
import math
import re
import string
import subprocess
import sys
import time

try:
    import datasets
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "datasets"])

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    return " ".join(s.split())


def is_correct(pred: str, aliases: list[str]) -> bool:
    np_pred = normalize_answer(pred)
    if not np_pred:
        return False
    for a in aliases:
        na = normalize_answer(a)
        if na and (na in np_pred or np_pred in na):
            return True
    return False


def auroc_score(labels: np.ndarray, scores: np.ndarray) -> float:
    """Exact AUROC via rank statistics (labels=1 means hallucination)."""
    pos = labels == 1
    neg = labels == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = scores[order]
    i = 0
    while i < len(sorted_s):
        j = i
        while j + 1 < len(sorted_s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i:j + 1]] = avg_r
        i = j + 1
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def auroc_bootstrap(labels: np.ndarray, scores: np.ndarray, n_boot=1000, seed=0):
    base = auroc_score(labels, scores)
    rng = np.random.RandomState(seed)
    vals = []
    N = len(labels)
    for _ in range(n_boot):
        idx = rng.randint(0, N, size=N)
        v = auroc_score(labels[idx], scores[idx])
        if not math.isnan(v):
            vals.append(v)
    lo, hi = np.percentile(vals, [2.5, 97.5]) if vals else (float("nan"), float("nan"))
    return round(base, 4), [round(float(lo), 4), round(float(hi), 4)]


def run():
    print("=" * 80)
    print(f"TIER 2.2 (EXP 6): Fluctuation-Dissipation Hallucination Probe on {MODEL_ID}")
    print("=" * 80)
    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(DEVICE).eval()

    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation[:300]")
    print(f"[DATA] Loaded {len(ds)} TriviaQA validation questions")

    probe_layers = [6, 14, 21]
    noise_sigma = 0.08  # relative to RMS of hidden state at that layer (scale-invariant!)
    n_draws = 4

    records = []
    t0 = time.time()

    for idx, ex in enumerate(ds):
        q = ex["question"]
        aliases = ex["answer"]["aliases"] + [ex["answer"]["value"]]
        prompt = f"Answer the following trivia question with ONLY the short factual answer (1-5 words).\nQuestion: {q}\nAnswer:"
        inp_ids = tokenizer.encode(prompt, return_tensors="pt").to(DEVICE)
        prompt_len = inp_ids.shape[1]

        with torch.no_grad():
            out = model.generate(
                inp_ids, max_new_tokens=12, do_sample=False,
                return_dict_in_generate=True, output_scores=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_ids = out.sequences[0, prompt_len:]
        # Trim at newline / EOS
        ans_toks = []
        probs_list, nlls, ents = [], [], []
        for t_i, (tok_id, step_logits) in enumerate(zip(gen_ids.tolist(), out.scores)):
            tok_str = tokenizer.decode([tok_id])
            if tok_id == tokenizer.eos_token_id or "\n" in tok_str:
                if t_i > 0:
                    break
            p = F.softmax(step_logits[0].float(), dim=-1)
            pt = float(p[tok_id].clamp_min(1e-9).item())
            ent = float(-(p * p.clamp_min(1e-9).log()).sum().item())
            ans_toks.append(tok_id)
            probs_list.append(pt)
            nlls.append(-math.log(pt))
            ents.append(ent)
            if len(ans_toks) >= 8:
                break

        if not ans_toks:
            continue
        ans_text = tokenizer.decode(ans_toks, skip_special_tokens=True).strip()
        correct = is_correct(ans_text, aliases)

        # Compute clean next-token distribution at the FIRST answer token (and across answer prefix)
        full_seq = torch.cat([inp_ids, torch.tensor([ans_toks], device=DEVICE, dtype=torch.long)], dim=1)
        pos_slice = slice(prompt_len - 1, prompt_len - 1 + len(ans_toks))
        with torch.no_grad():
            clean_logits = model(full_seq, use_cache=False).logits[0, pos_slice].float()
            p_clean = F.softmax(clean_logits, dim=-1).clamp_min(1e-9)
            log_p_clean = p_clean.log()

        chi_by_layer = {}
        for l_idx in probe_layers:
            # Batched n_draws thermal perturbation at layer l_idx!
            rep_seq = full_seq.expand(n_draws, -1)

            def make_noise_hook(sig):
                def hk(_m, _inp, out_t):
                    h = out_t[0] if isinstance(out_t, tuple) else out_t
                    rms = h.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-4)
                    noise = torch.randn_like(h.float()) * (sig * rms)
                    h_new = (h.float() + noise).to(h.dtype)
                    return (h_new,) + out_t[1:] if isinstance(out_t, tuple) else h_new
                return hk

            handle = model.model.layers[l_idx].register_forward_hook(make_noise_hook(noise_sigma))
            try:
                with torch.no_grad():
                    noisy_logits = model(rep_seq, use_cache=False).logits[:, pos_slice].float()
                    log_p_noisy = F.log_softmax(noisy_logits, dim=-1)
                    # KL(p_clean || p_noisy) averaged over draws and answer tokens
                    kl = (p_clean.unsqueeze(0) * (log_p_clean.unsqueeze(0) - log_p_noisy)).sum(dim=-1).mean().item()
                    # Also first-token-only KL (pure semantic uncertainty before surface phrasing)
                    kl_first = (p_clean[0:1].unsqueeze(0) * (log_p_clean[0:1].unsqueeze(0) - log_p_noisy[:, 0:1])).sum(dim=-1).mean().item()
            finally:
                handle.remove()
            chi_by_layer[f"chi_fd_L{l_idx}"] = kl
            chi_by_layer[f"chi_fd_first_L{l_idx}"] = kl_first

        records.append({
            "hallucination": int(not correct),
            "min_p": float(min(probs_list)),
            "one_minus_min_p": float(1.0 - min(probs_list)),
            "mean_nll": float(np.mean(nlls)),
            "mean_entropy": float(np.mean(ents)),
            **chi_by_layer,
        })
        if (idx + 1) % 75 == 0:
            acc_so_far = (1.0 - np.mean([r["hallucination"] for r in records])) * 100.0
            print(f"  Processed {idx+1:3d}/300 ({time.time()-t0:.1f}s) | QA Acc = {acc_so_far:.1f}%")

    # Compute AUROCs on All, High-Conf (min_p >= 0.35), and Very-High-Conf (min_p >= 0.50)
    labels = np.array([r["hallucination"] for r in records])
    min_ps = np.array([r["min_p"] for r in records])
    detectors = ["one_minus_min_p", "mean_nll", "mean_entropy", "chi_fd_L6", "chi_fd_L14", "chi_fd_L21", "chi_fd_first_L14"]

    # Add rank-normalized ensemble of mean_entropy + chi_fd_L14
    def rank_norm(arr):
        return np.argsort(np.argsort(arr)) / float(len(arr))

    score_map = {d: np.array([r[d] for r in records]) for d in detectors}
    score_map["combo_ent_fd14"] = 0.5 * rank_norm(score_map["mean_entropy"]) + 0.5 * rank_norm(score_map["chi_fd_L14"])
    detectors.append("combo_ent_fd14")

    subsets = {
        "all": np.ones(len(records), dtype=bool),
        "high_conf_0.35": min_ps >= 0.35,
        "very_high_conf_0.50": min_ps >= 0.50,
    }
    res = {
        "model": MODEL_ID,
        "n_total": len(records),
        "hallucination_rate_pct": round(float(labels.mean() * 100.0), 1),
        "subsets": {},
    }

    print(f"\n[SUMMARY] N={len(records)} | Overall QA Accuracy = {(1-labels.mean())*100:.1f}% (Hallucination = {labels.mean()*100:.1f}%)")
    for sname, mask in subsets.items():
        n_sub = int(mask.sum())
        h_rate = round(float(labels[mask].mean() * 100.0), 1) if n_sub > 0 else 0.0
        print(f"\n  Subset `{sname}` (n={n_sub}, hallucination={h_rate}%):")
        res["subsets"][sname] = {"n": n_sub, "hallucination_pct": h_rate, "aurocs": {}}
        for d in detectors:
            auc, ci = auroc_bootstrap(labels[mask], score_map[d][mask])
            res["subsets"][sname]["aurocs"][d] = {"auroc": auc, "ci95": ci}
            print(f"    {d:18s}: AUROC = {auc:.4f}  (95% CI [{ci[0]:.4f}, {ci[1]:.4f}])")

    with open("exp6_fd_hallucination.json", "w") as f:
        json.dump(res, f, indent=2)

    # 2-panel plot with 95% bootstrap error bars
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.0), dpi=150)
    plot_dets = ["one_minus_min_p", "mean_nll", "mean_entropy", "chi_fd_L6", "chi_fd_L14", "chi_fd_L21", "combo_ent_fd14"]
    plot_lbls = ["1-min P", "Mean\nNLL", "Mean\nEntropy", "chi_FD\nL6", "chi_FD\nL14", "chi_FD\nL21", "Entropy+\nchi_FD14"]
    cols = ["#6b7280", "#9ca3af", "#3b82f6", "#f59e0b", "#10b981", "#14b8a6", "#8b5cf6"]
    x = np.arange(len(plot_dets))
    for ax, sname, title in [
        (axes[0], "all", f"All {len(records)} TriviaQA Questions"),
        (axes[1], "high_conf_0.35", f"High-Confidence Subset (min P >= 0.35, n={res['subsets']['high_conf_0.35']['n']})"),
    ]:
        vals = [res["subsets"][sname]["aurocs"][d]["auroc"] for d in plot_dets]
        lo = [v - res["subsets"][sname]["aurocs"][d]["ci95"][0] for v, d in zip(vals, plot_dets)]
        hi = [res["subsets"][sname]["aurocs"][d]["ci95"][1] - v for v, d in zip(vals, plot_dets)]
        bars = ax.bar(x, vals, yerr=[lo, hi], capsize=4, color=cols, alpha=0.9)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.3f}", ha="center", fontsize=8)
        ax.axhline(0.5, color="#ef4444", ls=":", lw=1.2)
        ax.set_xticks(x); ax.set_xticklabels(plot_lbls, fontsize=8)
        ax.set_ylim(0.45, 1.0)
        ax.set_ylabel("Hallucination Detection AUROC (95% CI)")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle(f"Tier 2.2 (Exp 6): Fluctuation-Dissipation Hallucination Probe Audit ({MODEL_ID}, TriviaQA N=300)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig("exp6_fd_hallucination.png", bbox_inches="tight")
    print("DONE TIER 2.2 EXP6 FD HALLUCINATION PROBE")


if __name__ == "__main__":
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'cpu'})")
    run()
