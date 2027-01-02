"""
Step 1: Build Strict, Deduplicated, Leak-Free Zero-CoT Tool-Calling Dataset (10K Train / 400 Eval)
and Benchmark Arm 0 (Stock Qwen/Qwen3-0.6B, enable_thinking=False) + mean_entropy Escalation AUROC.

Sources (all ungated HF):
  - argilla/apigen-function-calling (xLAM + APIGen verified single & parallel tool calls)
  - interstellarninja/hermes_reasoning_tool_use (Nvidia-When2Call relevance/abstain, ToolAce,
    Nous-Hermes, Glaive, Xlam — with frontier <think> stripped for Zero-CoT targets!)

Buckets (strictly disjoint by normalized query + tool-set hash):
  - easy           : single tool call, 1-3 tools
  - medium         : 4+ tools or 2+ parallel calls
  - hard_multistep : multi-turn / multi-step with prior <tool_response> context
  - abstain        : tools provided, must NOT call any tool (irrelevant / missing required param)
"""

import hashlib
import json
import math
import os
import random
import re
import time
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_ID = "Qwen/Qwen3-0.6B"
SEED = 42
MAX_PROMPT_TOKENS = 1100

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

THINK_RE = re.compile(r"<think>.*?</think>\s*", flags=re.S)
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", flags=re.S)


def strip_think(text: str) -> str:
    if not text:
        return ""
    s = THINK_RE.sub("", text).strip()
    # In case of unclosed <think>
    if "<think>" in s and "</think>" not in s:
        return ""
    return s


def normalize_tool_def(t: dict) -> dict | None:
    if not isinstance(t, dict):
        return None
    if t.get("type") == "function" and isinstance(t.get("function"), dict):
        fn = t["function"]
    else:
        fn = t
    name = fn.get("name")
    if not name or not isinstance(name, str):
        return None
    desc = str(fn.get("description") or "").strip()[:240]
    params = fn.get("parameters")
    if isinstance(params, str):
        try:
            params = json.loads(params)
        except Exception:
            params = {}
    if not isinstance(params, dict):
        params = {}
    # Normalize flat APIGen parameter dicts into JSON Schema object
    if "properties" not in params and "type" not in params:
        props = {}
        req = []
        for k, v in params.items():
            if isinstance(v, dict):
                ptype = str(v.get("type", "string")).lower()
                if ptype in ("str", "string"):
                    ptype = "string"
                elif ptype in ("int", "integer"):
                    ptype = "integer"
                elif ptype in ("float", "number"):
                    ptype = "number"
                elif ptype in ("bool", "boolean"):
                    ptype = "boolean"
                elif ptype in ("list", "array"):
                    ptype = "array"
                elif ptype in ("dict", "object"):
                    ptype = "object"
                else:
                    ptype = "string"
                prop = {"type": ptype}
                if v.get("description"):
                    prop["description"] = str(v["description"])[:140]
                if "default" not in v:
                    req.append(k)
                props[k] = prop
            else:
                props[k] = {"type": "string"}
        schema = {"type": "object", "properties": props}
        if req:
            schema["required"] = req
    else:
        schema = params
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": schema,
        },
    }


def parse_tools_field(raw_tools) -> list[dict]:
    if isinstance(raw_tools, str):
        try:
            raw_tools = json.loads(raw_tools)
        except Exception:
            return []
    if isinstance(raw_tools, dict):
        raw_tools = [raw_tools]
    if not isinstance(raw_tools, list):
        return []
    out = []
    seen = set()
    for t in raw_tools:
        nt = normalize_tool_def(t)
        if nt and nt["function"]["name"] not in seen:
            seen.add(nt["function"]["name"])
            out.append(nt)
    return out


def parse_tool_calls_from_text(text: str) -> list[dict]:
    calls = []
    for m in TOOL_CALL_RE.finditer(text):
        raw = m.group(1).strip()
        try:
            obj = json.loads(raw)
        except Exception:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("name"), str):
            args = obj.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    continue
            if not isinstance(args, dict):
                continue
            calls.append({"name": obj["name"], "arguments": args})
    return calls


def format_tool_calls_target(calls: list[dict]) -> str:
    blocks = []
    for c in calls:
        payload = json.dumps({"name": c["name"], "arguments": c["arguments"]}, ensure_ascii=False)
        blocks.append(f"<tool_call>\n{payload}\n</tool_call>")
    return "\n".join(blocks)


def norm_query_key(q: str) -> str:
    q = re.sub(r"\s+", " ", q.lower().strip())
    q = re.sub(r"[^a-z0-9 ]", "", q)
    return hashlib.md5(q[:200].encode()).hexdigest()[:16]


def build_datasets(tok):
    print("Loading datasets...")
    ds_api = load_dataset("argilla/apigen-function-calling", split="train")
    ds_hr = load_dataset("interstellarninja/hermes_reasoning_tool_use", split="train")

    buckets = defaultdict(list)
    seen_q = set()

    # --- 1. Parse APIGen (xLAM) for easy & medium (single + parallel) ---
    api_indices = list(range(len(ds_api)))
    random.shuffle(api_indices)
    for idx in api_indices:
        if len(buckets["easy"]) >= 4500 and len(buckets["medium"]) >= 4500:
            break
        row = ds_api[idx]
        q = str(row.get("query") or "").strip()
        if not q or len(q) < 10 or len(q) > 800:
            continue
        qk = norm_query_key(q)
        if qk in seen_q:
            continue
        tools = parse_tools_field(row.get("tools"))
        if not tools or len(tools) > 12:
            continue
        tool_names = {t["function"]["name"] for t in tools}
        try:
            ans = json.loads(row["answers"]) if isinstance(row["answers"], str) else row["answers"]
        except Exception:
            continue
        if not isinstance(ans, list) or not ans:
            continue
        valid_calls = []
        ok = True
        for c in ans:
            if not isinstance(c, dict) or c.get("name") not in tool_names:
                ok = False
                break
            args = c.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    ok = False
                    break
            if not isinstance(args, dict):
                ok = False
                break
            valid_calls.append({"name": c["name"], "arguments": args})
        if not ok or not valid_calls or len(valid_calls) > 4:
            continue

        bucket = "easy" if (len(tools) <= 3 and len(valid_calls) == 1) else "medium"
        if len(buckets[bucket]) >= 4500:
            continue

        msgs = [{"role": "user", "content": q}]
        prompt_str = tok.apply_chat_template(
            msgs, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        if len(tok.encode(prompt_str)) > MAX_PROMPT_TOKENS:
            continue
        target_str = format_tool_calls_target(valid_calls)
        seen_q.add(qk)
        buckets[bucket].append({
            "bucket": bucket,
            "source": "apigen",
            "tools": tools,
            "messages": msgs,
            "target_calls": valid_calls,
            "target_text": target_str,
            "expect_tool": True,
            "tool_sig": "|".join(sorted(tool_names)),
        })

    print(f"After APIGen: easy={len(buckets['easy'])}, medium={len(buckets['medium'])}")

    # --- 2. Parse Hermes Reasoning Tool Use (multiturn/multistep + relevance/abstain) ---
    hr_indices = list(range(len(ds_hr)))
    random.shuffle(hr_indices)
    for idx in hr_indices:
        if len(buckets["hard_multistep"]) >= 3600 and len(buckets["abstain"]) >= 2400:
            break
        row = ds_hr[idx]
        sc = row.get("scenario_category", "")
        if sc not in ("multiturn", "multistep", "relevance"):
            continue
        tools = parse_tools_field(row.get("tools"))
        if not tools or len(tools) > 12:
            continue
        tool_names = {t["function"]["name"] for t in tools}
        conv = row.get("conversations") or []
        # Extract clean Zero-CoT turns
        history = []
        last_user = ""
        for turn in conv:
            frm = turn.get("from", "")
            val = str(turn.get("value") or "")
            if frm == "system":
                continue
            elif frm == "human":
                last_user = val.strip()
                history.append({"role": "user", "content": val.strip()})
            elif frm == "gpt":
                clean_v = strip_think(val)
                if not clean_v:
                    history = []
                    break
                calls = parse_tool_calls_from_text(clean_v)
                if calls:
                    # Check if this is a multi-step/multi-turn target (after at least one tool response!)
                    has_prior_tool = any(m["role"] == "tool" for m in history)
                    if sc in ("multiturn", "multistep") and has_prior_tool and len(buckets["hard_multistep"]) < 3600:
                        if all(c["name"] in tool_names for c in calls) and len(calls) <= 4:
                            qk = norm_query_key(last_user + "|" + str(len(history)) + "|" + calls[0]["name"])
                            if qk not in seen_q:
                                prompt_str = tok.apply_chat_template(
                                    history, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False
                                )
                                if len(tok.encode(prompt_str)) <= MAX_PROMPT_TOKENS:
                                    seen_q.add(qk)
                                    buckets["hard_multistep"].append({
                                        "bucket": "hard_multistep",
                                        "source": f"hermes_{sc}",
                                        "tools": tools,
                                        "messages": list(history),
                                        "target_calls": calls,
                                        "target_text": format_tool_calls_target(calls),
                                        "expect_tool": True,
                                        "tool_sig": "|".join(sorted(tool_names)),
                                    })
                    # Append assistant tool call turn to history for subsequent turns
                    history.append({
                        "role": "assistant",
                        "tool_calls": [
                            {"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                            for c in calls
                        ],
                    })
                else:
                    # Plain text response (no tool call)
                    if sc == "relevance" and len(history) == 1 and history[0]["role"] == "user" and len(buckets["abstain"]) < 2400:
                        qk = norm_query_key(last_user)
                        if qk not in seen_q and 15 <= len(clean_v) <= 500:
                            # Keep concise direct abstention (first 2 sentences, <= 220 chars)
                            short_ans = clean_v.split("\n")[0].strip()
                            if len(short_ans) > 220:
                                short_ans = short_ans[:217].rsplit(" ", 1)[0] + "..."
                            if short_ans and "<tool_call>" not in short_ans:
                                prompt_str = tok.apply_chat_template(
                                    history, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False
                                )
                                if len(tok.encode(prompt_str)) <= MAX_PROMPT_TOKENS:
                                    seen_q.add(qk)
                                    buckets["abstain"].append({
                                        "bucket": "abstain",
                                        "source": "hermes_when2call",
                                        "tools": tools,
                                        "messages": list(history),
                                        "target_calls": [],
                                        "target_text": short_ans,
                                        "expect_tool": False,
                                        "tool_sig": "|".join(sorted(tool_names)),
                                    })
                    history.append({"role": "assistant", "content": clean_v[:500]})
            elif frm == "tool":
                # Strip <tool_response> tags so Qwen3 template wraps them cleanly
                clean_t = re.sub(r"</?tool_response>", "", val).strip()
                if len(clean_t) > 600:
                    clean_t = clean_t[:600] + "..."
                history.append({"role": "tool", "content": clean_t})

    print({k: len(v) for k, v in buckets.items()})

    # Strict disjoint split: group by tool_sig so eval tool-sets do not leak from train!
    train_data, eval_data = [], []
    eval_quota = {"easy": 100, "medium": 100, "hard_multistep": 100, "abstain": 100}
    train_quota = {"easy": 3000, "medium": 3000, "hard_multistep": 2500, "abstain": 1500}

    for b in ("easy", "medium", "hard_multistep", "abstain"):
        items = buckets[b]
        by_sig = defaultdict(list)
        for it in items:
            by_sig[it["tool_sig"]].append(it)
        sigs = list(by_sig.keys())
        random.shuffle(sigs)
        b_eval, b_train = [], []
        for s in sigs:
            grp = by_sig[s]
            if len(b_eval) < eval_quota[b] and len(grp) <= 6:
                take = min(len(grp), eval_quota[b] - len(b_eval))
                b_eval.extend(grp[:take])
            else:
                b_train.extend(grp)
        random.shuffle(b_train)
        b_train = b_train[:train_quota[b]]
        eval_data.extend(b_eval)
        train_data.extend(b_train)
        print(f"  Split `{b:14s}`: train={len(b_train):4d} | eval={len(b_eval):3d} (0% tool-set overlap)")

    random.shuffle(train_data)
    with open("train_tool_10k.jsonl", "w") as f:
        for row in train_data:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open("eval_tool_400.jsonl", "w") as f:
        for row in eval_data:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return train_data, eval_data


# ===========================================================================
# Strict AST Scoring + Entropy / Escalation Metrics
# ===========================================================================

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


def score_prediction(pred_text: str, item: dict) -> dict:
    pred_calls = parse_tool_calls_from_text(pred_text)
    expect_tool = item["expect_tool"]
    if not expect_tool:
        ast_ok = len(pred_calls) == 0
        name_ok = ast_ok
        json_ok = True
        return {"ast_ok": ast_ok, "name_ok": name_ok, "json_ok": json_ok, "n_pred": len(pred_calls)}

    gold_calls = item["target_calls"]
    has_tag = "<tool_call>" in pred_text
    json_ok = (len(pred_calls) > 0) if has_tag else False
    pred_names = sorted(c["name"].strip().lower() for c in pred_calls)
    gold_names = sorted(c["name"].strip().lower() for c in gold_calls)
    name_ok = pred_names == gold_names

    pred_canon = sorted(canonical_call(c) for c in pred_calls)
    gold_canon = sorted(canonical_call(c) for c in gold_calls)
    ast_ok = pred_canon == gold_canon
    return {"ast_ok": ast_ok, "name_ok": name_ok, "json_ok": json_ok, "n_pred": len(pred_calls)}


def auroc_score(labels: np.ndarray, scores: np.ndarray) -> float:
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
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


@torch.no_grad()
def evaluate_model(model, tok, eval_data, label="base_qwen3_0.6b"):
    model.eval()
    records = []
    t0 = time.time()
    for i, item in enumerate(eval_data):
        prompt = tok.apply_chat_template(
            item["messages"], tools=item["tools"], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inp = tok(prompt, return_tensors="pt").to(DEVICE)
        plen = inp.input_ids.shape[1]
        t_s = time.time()
        out = model.generate(
            **inp,
            max_new_tokens=160,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
            pad_token_id=tok.eos_token_id,
        )
        gen_ms = (time.time() - t_s) * 1000.0
        gen_ids = out.sequences[0, plen:]
        ents, probs = [], []
        for tok_id, step_logits in zip(gen_ids.tolist(), out.scores):
            if tok_id == tok.eos_token_id:
                break
            p = F.softmax(step_logits[0].float(), dim=-1)
            pt = float(p[tok_id].clamp_min(1e-9).item())
            ent = float(-(p * p.clamp_min(1e-9).log()).sum().item())
            ents.append(ent)
            probs.append(pt)
        pred_text = tok.decode(gen_ids, skip_special_tokens=True).strip()
        sc = score_prediction(pred_text, item)
        records.append({
            "bucket": item["bucket"],
            "ast_ok": int(sc["ast_ok"]),
            "name_ok": int(sc["name_ok"]),
            "json_ok": int(sc["json_ok"]),
            "mean_entropy": float(np.mean(ents)) if ents else 0.0,
            "one_minus_min_p": float(1.0 - min(probs)) if probs else 1.0,
            "n_toks": len(ents),
            "gen_ms": gen_ms,
        })
        if (i + 1) % 100 == 0:
            acc = np.mean([r["ast_ok"] for r in records]) * 100
            print(f"  [{label}] {i+1}/{len(eval_data)} ({time.time()-t0:.1f}s) | AST={acc:.1f}%")

    # Aggregate
    res = {"label": label, "n": len(records), "buckets": {}}
    for b in ("easy", "medium", "hard_multistep", "abstain"):
        sub = [r for r in records if r["bucket"] == b]
        res["buckets"][b] = {
            "n": len(sub),
            "ast_acc": round(float(np.mean([r["ast_ok"] for r in sub]) * 100), 2),
            "name_acc": round(float(np.mean([r["name_ok"] for r in sub]) * 100), 2),
            "json_ok": round(float(np.mean([r["json_ok"] for r in sub]) * 100), 2),
        }
    res["overall_ast_acc"] = round(float(np.mean([r["ast_ok"] for r in records]) * 100), 2)
    res["overall_name_acc"] = round(float(np.mean([r["name_ok"] for r in records]) * 100), 2)
    res["avg_toks"] = round(float(np.mean([r["n_toks"] for r in records])), 1)
    res["avg_ms"] = round(float(np.mean([r["gen_ms"] for r in records])), 1)

    errs = np.array([1 - r["ast_ok"] for r in records])
    ent_s = np.array([r["mean_entropy"] for r in records])
    mp_s = np.array([r["one_minus_min_p"] for r in records])
    res["entropy_error_auroc"] = round(auroc_score(errs, ent_s), 4)
    res["minp_error_auroc"] = round(auroc_score(errs, mp_s), 4)

    # Selective accuracy if top-k% highest-entropy queries escalate to a 95%-accurate teacher
    order = np.argsort(ent_s)  # ascending entropy = most confident first
    sel = {}
    for esc_pct in (0, 10, 20, 30):
        keep_n = int(round(len(records) * (1.0 - esc_pct / 100.0)))
        kept_acc = float(np.mean([records[j]["ast_ok"] for j in order[:keep_n]])) * 100 if keep_n > 0 else 100.0
        sel[f"esc_{esc_pct}pct_kept_acc"] = round(kept_acc, 2)
    res["selective_acc"] = sel
    return res


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    train_data, eval_data = build_datasets(tok)

    print(f"\nEvaluating Arm 0: Stock {MODEL_ID} (Zero-CoT, enable_thinking=False)...")
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(DEVICE)
    base_res = evaluate_model(model, tok, eval_data, label="arm0_base_qwen3_0.6b")
    print("\n=== ARM 0 BASELINE SUMMARY ===")
    print(json.dumps(base_res, indent=2))
    with open("arm0_baseline.json", "w") as f:
        json.dump(base_res, f, indent=2)
    print("DONE STEP 1 DATASET & ARM 0 BASELINE")


if __name__ == "__main__":
    main()
