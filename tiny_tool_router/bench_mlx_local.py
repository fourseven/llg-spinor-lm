"""
Step 5 (Local Apple M1 Pro): Convert Winning Fine-Tuned Student Checkpoint to MLX 4-Bit
(<400 MB on disk) and Measure Real Live Apple Silicon Latency (TTFT, ms/call, tok/s, RSS MB)
+ AST Accuracy + Entropy Escalation Curve on `eval_tool_400.jsonl` and `local_agent_suite_40.jsonl`.
"""

import json
import os
import re
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from router import TinyToolRouter, parse_tool_calls

ROOT = Path("/Users/mathew/Development/llg-spinor-lm/tiny_tool_router")
HF_CKPT = ROOT / "best_student_fp16"
MLX_OUT = ROOT / "mlx_model_4bit"
EVAL_400 = ROOT / "results/eval_tool_400.jsonl"
AGENT_40 = ROOT / "results/local_agent_suite_40.jsonl"
OUT_JSON = ROOT / "results/mlx_m1pro_bench.json"


def norm_val(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return round(float(v), 4)
    if isinstance(v, str):
        return re.sub(r"\s+", " ", v.strip().lower())
    if isinstance(v, list):
        return [norm_val(x) for x in v]
    if isinstance(v, dict):
        return {str(k).strip().lower(): norm_val(val) for k, val in sorted(v.items())}
    return v


def canonical_call(c: dict) -> str:
    return json.dumps(
        {"name": c["name"].strip().lower(), "arguments": norm_val(c.get("arguments", {}))},
        sort_keys=True,
    )


def score_calls(pred_calls: list[dict], item: dict) -> dict:
    if not item["expect_tool"]:
        ok = len(pred_calls) == 0
        return {"ast_ok": ok, "name_ok": ok}
    gold = item["target_calls"]
    name_ok = sorted(c["name"].strip().lower() for c in pred_calls) == sorted(c["name"].strip().lower() for c in gold)
    ast_ok = sorted(canonical_call(c) for c in pred_calls) == sorted(canonical_call(c) for c in gold)
    return {"ast_ok": ast_ok, "name_ok": name_ok}


def dir_size_mb(p: Path) -> float:
    return round(sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / (1024 * 1024), 1)


def auroc_score(labels: np.ndarray, scores: np.ndarray) -> float:
    pos, neg = labels == 1, labels == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    s_sorted = scores[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def main():
    if MLX_OUT.exists():
        shutil.rmtree(MLX_OUT)
    print(f"Converting {HF_CKPT} -> {MLX_OUT} (MLX 4-bit, group_size=64)...")
    subprocess.check_call([
        str(ROOT / ".venv/bin/python"), "-m", "mlx_lm", "convert",
        "--hf-path", str(HF_CKPT),
        "--mlx-path", str(MLX_OUT),
        "-q", "--q-bits", "4", "--q-group-size", "64",
    ])
    disk_mb = dir_size_mb(MLX_OUT)
    print(f"Converted MLX 4-bit size on disk: {disk_mb:.1f} MB")

    t_load0 = time.perf_counter()
    router = TinyToolRouter(str(MLX_OUT), tool_max_entropy_threshold=999.0, abstain_first_tok_entropy_threshold=999.0)
    load_s = round(time.perf_counter() - t_load0, 3)
    print(f"Loaded MLX 4-bit router in {load_s:.3f}s")

    with open(EVAL_400) as f:
        eval_400 = [json.loads(line) for line in f]
    with open(AGENT_40) as f:
        agent_40 = [json.loads(line) for line in f]

    # Warmup 3 calls so Metal shader compilation doesn't skew latency
    for w in eval_400[:3]:
        router.route(w["messages"], w["tools"], max_tokens=64, allow_escalation=False)

    def run_eval(items, name):
        recs = []
        t0 = time.perf_counter()
        for i, it in enumerate(items):
            res = router.route(it["messages"], it["tools"], max_tokens=144, allow_escalation=False)
            sc = score_calls(res.tool_calls, it)
            recs.append({
                "bucket": it["bucket"],
                "ast_ok": int(sc["ast_ok"]),
                "name_ok": int(sc["name_ok"]),
                "is_pred_tool": int("<tool_call>" in res.text),
                "ttft_ms": res.ttft_ms,
                "total_ms": res.total_ms,
                "n_tokens": res.n_tokens,
                "mean_entropy": res.mean_entropy,
                "max_entropy": res.max_entropy,
                "first_tok_entropy": res.first_tok_entropy,
                "one_minus_min_p": round(1.0 - res.min_prob, 4),
            })
            if (i + 1) % 100 == 0 or (i + 1) == len(items):
                acc = np.mean([r["ast_ok"] for r in recs]) * 100
                med_ttft = np.median([r["ttft_ms"] for r in recs])
                med_tot = np.median([r["total_ms"] for r in recs])
                print(f"  [{name}] {i+1:3d}/{len(items)} ({time.perf_counter()-t0:.1f}s) | AST={acc:.1f}% | TTFT={med_ttft:.1f}ms | Total={med_tot:.1f}ms")

        out = {"name": name, "n": len(recs), "buckets": {}}
        for b in ("easy", "medium", "hard_multistep", "abstain"):
            sub = [r for r in recs if r["bucket"] == b]
            if not sub:
                continue
            out["buckets"][b] = {
                "n": len(sub),
                "ast_acc": round(float(np.mean([r["ast_ok"] for r in sub]) * 100), 2),
                "name_acc": round(float(np.mean([r["name_ok"] for r in sub]) * 100), 2),
                "median_ttft_ms": round(float(np.median([r["ttft_ms"] for r in sub])), 1),
                "median_total_ms": round(float(np.median([r["total_ms"] for r in sub])), 1),
            }
        out["overall_ast_acc"] = round(float(np.mean([r["ast_ok"] for r in recs]) * 100), 2)
        out["overall_name_acc"] = round(float(np.mean([r["name_ok"] for r in recs]) * 100), 2)
        out["median_ttft_ms"] = round(float(np.median([r["ttft_ms"] for r in recs])), 1)
        out["p95_ttft_ms"] = round(float(np.percentile([r["ttft_ms"] for r in recs], 95)), 1)
        out["median_total_ms"] = round(float(np.median([r["total_ms"] for r in recs])), 1)
        out["mean_total_ms"] = round(float(np.mean([r["total_ms"] for r in recs])), 1)
        tot_toks = sum(r["n_tokens"] for r in recs)
        tot_dec_s = sum(max(0.001, (r["total_ms"] - r["ttft_ms"]) / 1000.0) for r in recs)
        out["decode_tok_s"] = round(tot_toks / max(tot_dec_s, 1e-6), 1)
        out["avg_tokens"] = round(float(np.mean([r["n_tokens"] for r in recs])), 1)

        errs = np.array([1 - r["ast_ok"] for r in recs])
        ent_s = np.array([r["mean_entropy"] for r in recs])
        fent_s = np.array([r["first_tok_entropy"] for r in recs])
        out["mean_entropy_auroc"] = round(auroc_score(errs, ent_s), 4)
        out["first_tok_entropy_auroc"] = round(auroc_score(errs, fent_s), 4)

        order = np.argsort(ent_s)
        sel = {}
        for esc_pct in (0, 10, 15, 20, 25, 30):
            keep_n = int(round(len(recs) * (1.0 - esc_pct / 100.0)))
            kept_acc = float(np.mean([recs[j]["ast_ok"] for j in order[:keep_n]])) * 100 if keep_n > 0 else 100.0
            sel[f"esc_{esc_pct}pct_kept_acc"] = round(kept_acc, 2)
            sel[f"esc_{esc_pct}pct_thresh"] = round(float(ent_s[order[keep_n - 1]]), 4) if keep_n > 0 else 0.0
        out["selective_acc"] = sel
        # Mode-aware selective accuracy on predicted tool calls (where peak entropy shines!)
        tool_recs = [r for r in recs if r["is_pred_tool"] == 1]
        if tool_recs:
            t_errs = np.array([1 - r["ast_ok"] for r in tool_recs])
            t_maxe = np.array([r["max_entropy"] for r in tool_recs])
            t_meane = np.array([r["mean_entropy"] for r in tool_recs])
            t_minp = np.array([r["one_minus_min_p"] for r in tool_recs])
            out["pred_tool_n"] = len(tool_recs)
            out["pred_tool_ast_acc"] = round(float((1 - t_errs.mean()) * 100), 2)
            out["pred_tool_max_entropy_auroc"] = round(auroc_score(t_errs, t_maxe), 4)
            out["pred_tool_mean_entropy_auroc"] = round(auroc_score(t_errs, t_meane), 4)
            out["pred_tool_minp_auroc"] = round(auroc_score(t_errs, t_minp), 4)
            t_order = np.argsort(t_maxe)
            t_sel = {}
            for esc_pct in (0, 10, 15, 20, 25, 30):
                keep_n = int(round(len(tool_recs) * (1.0 - esc_pct / 100.0)))
                kept_acc = float(np.mean([tool_recs[j]["ast_ok"] for j in t_order[:keep_n]])) * 100 if keep_n > 0 else 100.0
                t_sel[f"esc_{esc_pct}pct_kept_acc"] = round(kept_acc, 2)
                t_sel[f"esc_{esc_pct}pct_max_ent_thresh"] = round(float(t_maxe[t_order[keep_n - 1]]), 4) if keep_n > 0 else 0.0
            out["pred_tool_selective_acc"] = t_sel
        return out

    res_400 = run_eval(eval_400, "mlx4bit_eval400")
    res_ag40 = run_eval(agent_40, "mlx4bit_agent40")

    # Peak Metal + process RAM
    peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 1)
    peak_metal_mb = round(mx.get_peak_memory() / (1024 * 1024), 1)

    summary = {
        "hardware": "Apple M1 Pro (MLX 4-bit Metal)",
        "disk_size_mb": disk_mb,
        "load_time_s": load_s,
        "peak_metal_mb": peak_metal_mb,
        "peak_rss_mb": peak_rss_mb,
        "eval_400": res_400,
        "local_agent_40": res_ag40,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== LIVE M1 PRO MLX 4-BIT BENCHMARK ===")
    print(json.dumps(summary, indent=2))
    print("DONE STEP 5 MLX M1 PRO BENCHMARK")


if __name__ == "__main__":
    main()
