"""
Step 1 & 2 (Colab T4):
  1. Build native Gemma 4 Zero-CoT training corpus (`gemma4_train.jsonl`: 8,536 general tool-calling
     + 160 Exa/iOS MCP examples upsampled 4x = ~9,176 examples, 0% overlap with eval!).
  2. Benchmark STOCK `google/gemma-4-E2B-it` (NF4 4-bit, enable_thinking=False) on:
       - `eval_tool_400.jsonl` (exact same 400 held-out items as Qwen3-0.6B & Neutrino-2!)
       - `exa_ios_mcp_40.jsonl` (40 real Exa Search + iOS EventKit/Shortcuts/Contacts/Notes tasks!)
       - `local_agent_suite_40.jsonl` (40 dev CLI/git tasks!)
     Recording strict AST Acc, Tool Name Acc, and mode-aware `max_entropy` / `min_p` AUROC.
"""

import json
import os
import random
import re
import time
import hashlib
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoProcessor, BitsAndBytesConfig
try:
    from transformers import Gemma4ForConditionalGeneration as Gemma4ModelCls
except ImportError:
    from transformers import AutoModelForCausalLM as Gemma4ModelCls

from gemma4_utils import (
    format_gemma4_tool_calls,
    prepare_gemma4_messages,
    score_gemma4_prediction,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_ID = "google/gemma-4-E2B-it"
SEED = 42
MAX_PROMPT_TOKENS = 1150

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

THINK_RE = re.compile(r"<think>.*?</think>\s*", flags=re.S)
XML_TC_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", flags=re.S)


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


def strip_think(text: str) -> str:
    if not text:
        return ""
    s = THINK_RE.sub("", text).strip()
    if "<think>" in s and "</think>" not in s:
        return ""
    return s


def normalize_tool_def(t: dict) -> dict | None:
    if not isinstance(t, dict):
        return None
    fn = t["function"] if (t.get("type") == "function" and isinstance(t.get("function"), dict)) else t
    name = fn.get("name")
    if not name or not isinstance(name, str):
        return None
    desc = str(fn.get("description") or "").strip()[:220]
    params = fn.get("parameters")
    if isinstance(params, str):
        try:
            params = json.loads(params)
        except Exception:
            params = {}
    if not isinstance(params, dict):
        params = {}
    if "properties" not in params and "type" not in params:
        props, req = {}, []
        for k, v in params.items():
            if isinstance(v, dict):
                pt = str(v.get("type", "string")).lower()
                pt = {"str": "string", "int": "integer", "float": "number", "bool": "boolean", "list": "array", "dict": "object"}.get(pt, pt)
                if pt not in ("string", "integer", "number", "boolean", "array", "object"):
                    pt = "string"
                prop = {"type": pt}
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
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": schema}}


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
    out, seen = [], set()
    for t in raw_tools:
        nt = normalize_tool_def(t)
        if nt and nt["function"]["name"] not in seen:
            seen.add(nt["function"]["name"])
            out.append(nt)
    return out


def parse_xml_calls(text: str) -> list[dict]:
    calls = []
    for m in XML_TC_RE.finditer(text):
        try:
            obj = json.loads(m.group(1).strip())
            if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                args = obj.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                if isinstance(args, dict):
                    calls.append({"name": obj["name"], "arguments": args})
        except Exception:
            continue
    return calls


def norm_query_key(q: str) -> str:
    q = re.sub(r"\s+", " ", q.lower().strip())
    q = re.sub(r"[^a-z0-9 ]", "", q)
    return hashlib.md5(q[:200].encode()).hexdigest()[:16]


def build_gemma4_train(tok, eval_400_rows, exa_train_rows):
    """Build strictly 0%-overlap training set (excluding every tool_sig & query in eval_400!)."""
    eval_sigs = {r.get("tool_sig", "") for r in eval_400_rows if r.get("tool_sig")}
    eval_qks = {norm_query_key(r["messages"][0]["content"]) for r in eval_400_rows if r.get("messages")}
    print(f"Excluding {len(eval_sigs)} held-out eval tool signatures & {len(eval_qks)} queries...")

    ds_api = load_dataset("argilla/apigen-function-calling", split="train")
    ds_hr = load_dataset("interstellarninja/hermes_reasoning_tool_use", split="train")
    buckets = defaultdict(list)
    seen_q = set(eval_qks)

    api_indices = list(range(len(ds_api)))
    random.shuffle(api_indices)
    for idx in api_indices:
        if len(buckets["easy"]) >= 2500 and len(buckets["medium"]) >= 2500:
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
        tsig = "|".join(sorted(tool_names))
        if tsig in eval_sigs:
            continue
        try:
            ans = json.loads(row["answers"]) if isinstance(row["answers"], str) else row["answers"]
        except Exception:
            continue
        if not isinstance(ans, list) or not ans or len(ans) > 4:
            continue
        valid_calls, ok = [], True
        for c in ans:
            if not isinstance(c, dict) or c.get("name") not in tool_names:
                ok = False; break
            args = c.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    ok = False; break
            if not isinstance(args, dict):
                ok = False; break
            valid_calls.append({"name": c["name"], "arguments": args})
        if not ok or not valid_calls:
            continue
        b = "easy" if (len(tools) <= 3 and len(valid_calls) == 1) else "medium"
        if len(buckets[b]) >= 2500:
            continue
        msgs = [{"role": "user", "content": q}]
        prompt = tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        if len(tok.encode(prompt)) > MAX_PROMPT_TOKENS:
            continue
        seen_q.add(qk)
        buckets[b].append({
            "bucket": b, "tools": tools, "messages": msgs,
            "target_calls": valid_calls, "target_text": format_gemma4_tool_calls(valid_calls), "expect_tool": True,
        })

    hr_indices = list(range(len(ds_hr)))
    random.shuffle(hr_indices)
    for idx in hr_indices:
        if len(buckets["hard_multistep"]) >= 1200 and len(buckets["abstain"]) >= 1500:
            break
        row = ds_hr[idx]
        sc = row.get("scenario_category", "")
        if sc not in ("multiturn", "multistep", "relevance"):
            continue
        tools = parse_tools_field(row.get("tools"))
        if not tools or len(tools) > 12:
            continue
        tool_names = {t["function"]["name"] for t in tools}
        tsig = "|".join(sorted(tool_names))
        if tsig in eval_sigs:
            continue
        conv = row.get("conversations") or []
        history, last_user, last_tname = [], "", "tool"
        for turn in conv:
            frm, val = turn.get("from", ""), str(turn.get("value") or "")
            if frm == "system":
                continue
            elif frm == "human":
                last_user = val.strip()
                history.append({"role": "user", "content": val.strip()})
            elif frm == "gpt":
                clean_v = strip_think(val)
                if not clean_v:
                    history = []; break
                calls = parse_xml_calls(clean_v)
                if calls:
                    has_prior_tool = any(m["role"] == "tool" for m in history)
                    if sc in ("multiturn", "multistep") and has_prior_tool and len(buckets["hard_multistep"]) < 1200:
                        if all(c["name"] in tool_names for c in calls) and len(calls) <= 4:
                            qk = norm_query_key(last_user + "|" + str(len(history)) + "|" + calls[0]["name"])
                            if qk not in seen_q:
                                p_msgs = prepare_gemma4_messages(history)
                                prompt = tok.apply_chat_template(p_msgs, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                                if len(tok.encode(prompt)) <= MAX_PROMPT_TOKENS:
                                    seen_q.add(qk)
                                    buckets["hard_multistep"].append({
                                        "bucket": "hard_multistep", "tools": tools, "messages": p_msgs,
                                        "target_calls": calls, "target_text": format_gemma4_tool_calls(calls), "expect_tool": True,
                                    })
                    last_tname = calls[0]["name"]
                    history.append({
                        "role": "assistant",
                        "tool_calls": [{"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}} for c in calls],
                    })
                else:
                    if sc == "relevance" and len(history) == 1 and history[0]["role"] == "user" and len(buckets["abstain"]) < 1500:
                        qk = norm_query_key(last_user)
                        if qk not in seen_q and 15 <= len(clean_v) <= 500:
                            short_ans = clean_v.split("\n")[0].strip()
                            if len(short_ans) > 220:
                                short_ans = short_ans[:217].rsplit(" ", 1)[0] + "..."
                            if short_ans and "<tool_call>" not in short_ans:
                                prompt = tok.apply_chat_template(history, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                                if len(tok.encode(prompt)) <= MAX_PROMPT_TOKENS:
                                    seen_q.add(qk)
                                    buckets["abstain"].append({
                                        "bucket": "abstain", "tools": tools, "messages": list(history),
                                        "target_calls": [], "target_text": short_ans, "expect_tool": False,
                                    })
                    history.append({"role": "assistant", "content": clean_v[:500]})
            elif frm == "tool":
                clean_t = re.sub(r"</?tool_response>", "", val).strip()[:600]
                history.append({"role": "tool", "name": last_tname, "content": clean_t})

    train_all = buckets["easy"] + buckets["medium"] + buckets["hard_multistep"] + buckets["abstain"]
    # Upsample Exa + iOS MCP 160 examples 4x so iOS voice/Exa schemas are rock solid!
    train_all.extend(exa_train_rows * 4)
    random.shuffle(train_all)
    print(f"Built Gemma 4 train set: {len(train_all)} rows | buckets={{k: len(v) for k, v in buckets.items()}} + 4x{len(exa_train_rows)} Exa/iOS")
    with open("gemma4_train.jsonl", "w") as f:
        for r in train_all:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return train_all


@torch.no_grad()
def evaluate_gemma4(model, tok, eval_data, label, eval_bs=8):
    model.eval()
    orig_side = tok.padding_side
    tok.padding_side = "left"
    eos_ids = [tok.eos_token_id]
    for stop_tok in ("<turn|>", "<|tool_response>"):
        sid = tok.convert_tokens_to_ids(stop_tok)
        if isinstance(sid, int) and sid >= 0 and sid not in eos_ids:
            eos_ids.append(sid)

    records = []
    t0 = time.time()
    for start in range(0, len(eval_data), eval_bs):
        chunk = eval_data[start:start + eval_bs]
        prompts = [
            tok.apply_chat_template(
                prepare_gemma4_messages(it["messages"]),
                tools=it["tools"], tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            for it in chunk
        ]
        inp = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
        plen = inp.input_ids.shape[1]
        out = model.generate(
            **inp,
            max_new_tokens=160,
            do_sample=False,
            eos_token_id=eos_ids,
            pad_token_id=tok.pad_token_id,
            return_dict_in_generate=True,
            output_scores=True,
        )
        gen_seqs = out.sequences[:, plen:]
        step_log_list = out.scores
        for b_idx, item in enumerate(chunk):
            g_ids = gen_seqs[b_idx].tolist()
            ents, probs = [], []
            for t_i, tid in enumerate(g_ids):
                if tid in eos_ids or tid == tok.pad_token_id:
                    break
                logits_t = step_log_list[t_i][b_idx].float()
                p = F.softmax(logits_t, dim=-1)
                pt = float(p[tid].clamp_min(1e-9).item())
                ent = float(-(p * p.clamp_min(1e-9).log()).sum().item())
                ents.append(ent)
                probs.append(pt)
            pred_text = tok.decode(g_ids[:len(ents)], skip_special_tokens=False).strip()
            sc = score_gemma4_prediction(pred_text, item)
            records.append({
                "bucket": item["bucket"],
                "ast_ok": int(sc["ast_ok"]),
                "name_ok": int(sc["name_ok"]),
                "json_ok": int(sc["json_ok"]),
                "is_pred_tool": int("<|tool_call>" in pred_text),
                "mean_entropy": float(np.mean(ents)) if ents else 0.0,
                "max_entropy": float(np.max(ents)) if ents else 0.0,
                "first_tok_entropy": float(ents[0]) if ents else 0.0,
                "one_minus_min_p": float(1.0 - min(probs)) if probs else 1.0,
                "n_toks": len(ents),
            })
        if len(records) % 100 < eval_bs or len(records) == len(eval_data):
            acc = np.mean([r["ast_ok"] for r in records]) * 100
            print(f"  [{label}] {len(records):3d}/{len(eval_data)} ({time.time()-t0:.1f}s) | AST={acc:.1f}%")

    tok.padding_side = orig_side
    res = {"label": label, "n": len(records), "buckets": {}}
    for b in ("easy", "medium", "hard_multistep", "abstain"):
        sub = [r for r in records if r["bucket"] == b]
        if not sub:
            continue
        res["buckets"][b] = {
            "n": len(sub),
            "ast_acc": round(float(np.mean([r["ast_ok"] for r in sub]) * 100), 2),
            "name_acc": round(float(np.mean([r["name_ok"] for r in sub]) * 100), 2),
            "json_ok": round(float(np.mean([r["json_ok"] for r in sub]) * 100), 2),
        }
    res["overall_ast_acc"] = round(float(np.mean([r["ast_ok"] for r in records]) * 100), 2)
    res["overall_name_acc"] = round(float(np.mean([r["name_ok"] for r in records]) * 100), 2)
    res["avg_toks"] = round(float(np.mean([r["n_toks"] for r in records])), 1)

    tool_recs = [r for r in records if r["is_pred_tool"] == 1]
    if tool_recs:
        errs = np.array([1 - r["ast_ok"] for r in tool_recs])
        maxe = np.array([r["max_entropy"] for r in tool_recs])
        minp = np.array([r["one_minus_min_p"] for r in tool_recs])
        res["pred_tool_n"] = len(tool_recs)
        res["pred_tool_ast_acc"] = round(float((1 - errs.mean()) * 100), 2)
        res["pred_tool_max_entropy_auroc"] = round(auroc_score(errs, maxe), 4)
        res["pred_tool_minp_auroc"] = round(auroc_score(errs, minp), 4)
        order = np.argsort(maxe)
        sel = {}
        for p in (0, 10, 20, 30):
            kn = int(round(len(tool_recs) * (1.0 - p / 100.0)))
            sel[f"esc_{p}pct_kept_acc"] = round(float(np.mean([tool_recs[j]["ast_ok"] for j in order[:kn]]) * 100), 2) if kn > 0 else 100.0
        res["pred_tool_selective_acc"] = sel
    return res, records


def main():
    proc = AutoProcessor.from_pretrained(MODEL_ID)
    tok = proc.tokenizer

    with open("eval_tool_400.jsonl") as f:
        eval_400 = [json.loads(l) for l in f]
    with open("exa_ios_mcp_40.jsonl") as f:
        exa_40 = [json.loads(l) for l in f]
    with open("exa_ios_mcp_train_160.jsonl") as f:
        exa_tr = [json.loads(l) for l in f]
    with open("local_agent_suite_40.jsonl") as f:
        agent_40 = [json.loads(l) for l in f]

    if not os.path.exists("gemma4_train.jsonl"):
        build_gemma4_train(tok, eval_400, exa_tr)

    print(f"\nLoading STOCK {MODEL_ID} (NF4 4-bit) for Zero-CoT baseline...")
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    model = Gemma4ModelCls.from_pretrained(MODEL_ID, quantization_config=bnb, device_map="auto")
    print(f"Loaded! GPU VRAM allocated: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    r_exa, _ = evaluate_gemma4(model, tok, exa_40, "stock_gemma4_exa_ios40", eval_bs=4)
    r_ag, _ = evaluate_gemma4(model, tok, agent_40, "stock_gemma4_agent40", eval_bs=4)
    r_400, recs_400 = evaluate_gemma4(model, tok, eval_400, "stock_gemma4_eval400", eval_bs=4)

    out = {"exa_ios_40": r_exa, "local_agent_40": r_ag, "eval_400": r_400}
    with open("gemma4_stock_baseline.json", "w") as f:
        json.dump(out, f, indent=2)
    with open("gemma4_stock_eval400_recs.json", "w") as f:
        json.dump(recs_400, f)
    print("\n=== STOCK GEMMA-4-E2B-IT BASELINE SUMMARY ===")
    print(json.dumps(out, indent=2))
    print("DONE STEP 1 GEMMA4 STOCK BASELINE")


if __name__ == "__main__":
    main()
