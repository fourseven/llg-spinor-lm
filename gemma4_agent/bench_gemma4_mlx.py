"""
Step 4 & 5 (Local Apple M1 Pro): Benchmark ANY 4-bit MLX Gemma 4 E2B checkpoint (stock OR fine-tuned)
at bs=1 (zero padding!) across:
  1. `exa_ios_mcp_40.jsonl` (40 real Exa Search + iOS EventKit/Reminders/Notes/Contacts/Shortcuts/Abstain)
  2. `local_agent_suite_40.jsonl` (40 dev CLI/git tasks)
  3. `eval_tool_400.jsonl` (400 strict 0%-tool-set-overlap general tasks)
  4. LIVE SPOKEN AUDIO-IN TEST: 8 real 16kHz `.wav` voice commands fed straight into `AudioEncoder`!
"""

import argparse
import json
import resource
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from exa_ios_dataset import IOS_EXA_TOOLS
from gemma4_router import Gemma4ToolRouter
from gemma4_utils import score_gemma4_prediction

ROOT = Path("/Users/mathew/Development/llg-spinor-lm/gemma4_agent")
EVAL_400 = Path("/Users/mathew/Development/llg-spinor-lm/tiny_tool_router/results/eval_tool_400.jsonl")
AGENT_40 = Path("/Users/mathew/Development/llg-spinor-lm/tiny_tool_router/results/local_agent_suite_40.jsonl")
EXA_40 = ROOT / "data/exa_ios_mcp_40.jsonl"
AUDIO_DIR = ROOT / "audio_samples"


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


def eval_suite(router: Gemma4ToolRouter, items: list[dict], name: str):
    recs = []
    t0 = time.perf_counter()
    for i, it in enumerate(items):
        res = router.route(it["messages"], it["tools"], max_tokens=160, allow_escalation=False)
        sc = score_gemma4_prediction(res.text, it)
        recs.append({
            "bucket": it["bucket"],
            "ast_ok": int(sc["ast_ok"]),
            "name_ok": int(sc["name_ok"]),
            "is_pred_tool": int("<|tool_call>" in res.text),
            "ttft_ms": res.ttft_ms,
            "total_ms": res.total_ms,
            "n_tokens": res.n_tokens,
            "mean_entropy": res.mean_entropy,
            "max_entropy": res.max_entropy,
            "one_minus_min_p": round(1.0 - res.min_prob, 4),
        })
        if (i + 1) % 50 == 0 or (i + 1) == len(items):
            acc = np.mean([r["ast_ok"] for r in recs]) * 100
            med_t = np.median([r["total_ms"] for r in recs])
            print(f"  [{name}] {i+1:3d}/{len(items)} ({time.perf_counter()-t0:.1f}s) | AST={acc:.1f}% | med={med_t:.0f}ms")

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
    out["median_total_ms"] = round(float(np.median([r["total_ms"] for r in recs])), 1)
    tot_toks = sum(r["n_tokens"] for r in recs)
    tot_dec_s = sum(max(0.001, (r["total_ms"] - r["ttft_ms"]) / 1000.0) for r in recs)
    out["decode_tok_s"] = round(tot_toks / max(tot_dec_s, 1e-6), 1)

    tool_recs = [r for r in recs if r["is_pred_tool"] == 1]
    if tool_recs:
        errs = np.array([1 - r["ast_ok"] for r in tool_recs])
        maxe = np.array([r["max_entropy"] for r in tool_recs])
        minp = np.array([r["one_minus_min_p"] for r in tool_recs])
        out["pred_tool_n"] = len(tool_recs)
        out["pred_tool_ast_acc"] = round(float((1 - errs.mean()) * 100), 2)
        out["pred_tool_max_entropy_auroc"] = round(auroc_score(errs, maxe), 4)
        out["pred_tool_minp_auroc"] = round(auroc_score(errs, minp), 4)
        order = np.argsort(maxe)
        sel = {}
        for p in (0, 10, 20, 30):
            kn = int(round(len(tool_recs) * (1.0 - p / 100.0)))
            sel[f"esc_{p}pct_kept_acc"] = round(float(np.mean([tool_recs[j]["ast_ok"] for j in order[:kn]]) * 100), 2) if kn > 0 else 100.0
            sel[f"esc_{p}pct_thresh"] = round(float(maxe[order[kn - 1]]), 4) if kn > 0 else 0.0
        out["pred_tool_selective_acc"] = sel
    return out


def eval_live_audio(router: Gemma4ToolRouter, exa_40: list[dict]):
    """Feed 8 real spoken 16kHz .wav files directly into Gemma 4 AudioEncoder -> tool call!"""
    # Map each WAV file to its exact matching ground-truth item in exa_ios_mcp_40!
    wav_to_idx = [
        ("01_exa_search.wav", 0),
        ("02_exa_paper.wav", 1),
        ("03_reminder.wav", 3),
        ("04_calendar.wav", 2),
        ("05_contact.wav", 5),
        ("06_shortcut.wav", 6),
        ("07_parallel.wav", 18),
        ("08_abstain.wav", 30),
    ]
    audio_recs = []
    print("\n--- LIVE SPOKEN AUDIO-IN -> TOOL CALL BENCHMARK (8 WAVs) ---")
    for wname, idx in wav_to_idx:
        wpath = str(AUDIO_DIR / wname)
        gt = exa_40[idx]
        res = router.route(None, IOS_EXA_TOOLS, audio_path=wpath, max_tokens=140, allow_escalation=False)
        sc = score_gemma4_prediction(res.text, gt)
        rec = {
            "wav": wname,
            "bucket": gt["bucket"],
            "ast_ok": bool(sc["ast_ok"]),
            "name_ok": bool(sc["name_ok"]),
            "pred_calls": res.tool_calls,
            "gold_calls": gt["target_calls"],
            "max_entropy": res.max_entropy,
            "ttft_ms": res.ttft_ms,
            "total_ms": res.total_ms,
        }
        audio_recs.append(rec)
        print(f"  [{wname:18s}] AST={str(sc['ast_ok']):5s} Name={str(sc['name_ok']):5s} | {res.total_ms:6.0f}ms (TTFT {res.ttft_ms:5.0f}ms) | calls={res.tool_calls}")
    return {
        "n": len(audio_recs),
        "ast_acc": round(float(np.mean([r["ast_ok"] for r in audio_recs]) * 100), 2),
        "name_acc": round(float(np.mean([r["name_ok"] for r in audio_recs]) * 100), 2),
        "median_ttft_ms": round(float(np.median([r["ttft_ms"] for r in audio_recs])), 1),
        "median_total_ms": round(float(np.median([r["total_ms"] for r in audio_recs])), 1),
        "items": audio_recs,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-eval400", action="store_true")
    args = ap.parse_args()

    model_dir = Path(args.model)
    disk_mb = dir_size_mb(model_dir)
    t0 = time.perf_counter()
    router = Gemma4ToolRouter(str(model_dir), tool_max_entropy_threshold=999.0, abstain_first_tok_entropy_threshold=999.0)
    load_s = round(time.perf_counter() - t0, 2)
    print(f"Loaded {model_dir.name} ({disk_mb:.1f} MB) in {load_s:.2f}s")

    exa_40 = [json.loads(l) for l in open(EXA_40)]
    agent_40 = [json.loads(l) for l in open(AGENT_40)]
    eval_400 = [json.loads(l) for l in open(EVAL_400)]

    # Warmup
    _ = router.route(exa_40[0]["messages"], exa_40[0]["tools"], max_tokens=48, allow_escalation=False)

    res_audio = eval_live_audio(router, exa_40)
    res_exa = eval_suite(router, exa_40, f"{model_dir.name}_exa_ios40")
    res_ag = eval_suite(router, agent_40, f"{model_dir.name}_agent40")
    res_400 = None if args.skip_eval400 else eval_suite(router, eval_400, f"{model_dir.name}_eval400")

    summary = {
        "model_dir": str(model_dir),
        "disk_size_mb": disk_mb,
        "load_time_s": load_s,
        "peak_metal_mb": round(mx.get_peak_memory() / (1024 * 1024), 1),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 1),
        "live_audio_8": res_audio,
        "exa_ios_40": res_exa,
        "local_agent_40": res_ag,
        "eval_400": res_400,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved benchmark to {args.out}")
    print(json.dumps({k: v for k, v in summary.items() if k != "live_audio_8"}, indent=2))


if __name__ == "__main__":
    main()
