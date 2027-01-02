"""
Step 2 (Local M1 Pro): Benchmark Neutrino-2 (26.4B Looped, 4.84 GB) as the Local Teacher
Upper Bound on Stratified `eval_tool_400.jsonl` (60 items) + Distill/Verify 40 Real Local
Developer/CLI/Git/MCP Agent Scenarios (`local_agent_suite_40.jsonl`).

Cleanly spawns `fermion serve neutrino-2 --port 8011 --kv auto --temperature 0` and terminates
it on exit so zero RAM is left held afterward.
"""

import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from openai import OpenAI

ROOT = Path("/Users/mathew/Development/llg-spinor-lm/tiny_tool_router")
FERMION_BIN = str(ROOT / ".venv/bin/fermion")
EVAL_FILE = ROOT / "results/eval_tool_400.jsonl"
OUT_BENCH = ROOT / "results/neutrino2_teacher_low.json"
OUT_AGENT = ROOT / "results/local_agent_suite_40.jsonl"
PORT = 8011

THINK_RE = re.compile(r"<think>.*?</think>\s*", flags=re.S)
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", flags=re.S)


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


def extract_calls_from_response(msg) -> list[dict]:
    calls = []
    # 1. Native OpenAI structured tool_calls
    if getattr(msg, "tool_calls", None):
        for tc in msg.tool_calls:
            fn = getattr(tc, "function", None)
            if not fn:
                continue
            name = getattr(fn, "name", "")
            raw_args = getattr(fn, "arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except Exception:
                args = {}
            if name and isinstance(args, dict):
                calls.append({"name": name, "arguments": args})
    # 2. Fallback XML <tool_call> in content
    content = getattr(msg, "content", None) or ""
    if not calls and "<tool_call>" in content:
        for m in TOOL_CALL_RE.finditer(content):
            try:
                obj = json.loads(m.group(1).strip())
                if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                    args = obj.get("arguments", {})
                    if isinstance(args, str):
                        args = json.loads(args)
                    if isinstance(args, dict):
                        calls.append({"name": obj["name"], "arguments": args})
            except Exception:
                pass
    return calls


def score_calls(pred_calls: list[dict], item: dict) -> dict:
    if not item["expect_tool"]:
        ok = len(pred_calls) == 0
        return {"ast_ok": ok, "name_ok": ok}
    gold = item["target_calls"]
    name_ok = sorted(c["name"].strip().lower() for c in pred_calls) == sorted(c["name"].strip().lower() for c in gold)
    ast_ok = sorted(canonical_call(c) for c in pred_calls) == sorted(canonical_call(c) for c in gold)
    return {"ast_ok": ast_ok, "name_ok": name_ok}


def wait_for_server(port: int, timeout_s: int = 180):
    url = f"http://127.0.0.1:{port}/v1/models"
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(2.0)
    raise RuntimeError(f"fermion serve did not start on port {port} within {timeout_s}s")


def build_local_agent_prompts() -> list[dict]:
    """40 realistic local developer / CLI / git / repo / MCP tool-calling scenarios."""
    dev_tools = [
        {"type": "function", "function": {"name": "read_file", "description": "Read a file from the local workspace", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}}, "required": ["path"]}}},
        {"type": "function", "function": {"name": "grep_search", "description": "Search code matching a pattern in a directory", "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "path": {"type": "string"}}, "required": ["query"]}}},
        {"type": "function", "function": {"name": "run_shell", "description": "Run a safe read-only or test shell command", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
        {"type": "function", "function": {"name": "git_status", "description": "Check git status and current branch", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "git_diff", "description": "Show git diff for a file or staged changes", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "staged": {"type": "boolean"}}}}},
        {"type": "function", "function": {"name": "edit_file", "description": "Replace target text in a file with replacement text", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "target": {"type": "string"}, "replacement": {"type": "string"}}, "required": ["path", "target", "replacement"]}}},
        {"type": "function", "function": {"name": "list_dir", "description": "List files in a directory", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
        {"type": "function", "function": {"name": "send_slack", "description": "Send a message to a Slack channel", "parameters": {"type": "object", "properties": {"channel": {"type": "string"}, "text": {"type": "string"}}, "required": ["channel", "text"]}}},
    ]

    cases = [
        # --- 10 Easy single-tool dev calls ---
        ("easy", True, [{"role": "user", "content": "Show me lines 10 to 50 of src/server.py."}], [{"name": "read_file", "arguments": {"path": "src/server.py", "start_line": 10, "end_line": 50}}]),
        ("easy", True, [{"role": "user", "content": "Check the current git status."}], [{"name": "git_status", "arguments": {}}]),
        ("easy", True, [{"role": "user", "content": "Find all occurrences of `CayleyRot` in the `src` folder."}], [{"name": "grep_search", "arguments": {"query": "CayleyRot", "path": "src"}}]),
        ("easy", True, [{"role": "user", "content": "List everything inside `experiments/spinormind_eval`."}], [{"name": "list_dir", "arguments": {"path": "experiments/spinormind_eval"}}]),
        ("easy", True, [{"role": "user", "content": "Show me the staged git diff."}], [{"name": "git_diff", "arguments": {"staged": True}}]),
        ("easy", True, [{"role": "user", "content": "Run pytest on tests/test_router.py."}], [{"name": "run_shell", "arguments": {"command": "pytest tests/test_router.py"}}]),
        ("easy", True, [{"role": "user", "content": "Read `README.md`."}], [{"name": "read_file", "arguments": {"path": "README.md"}}]),
        ("easy", True, [{"role": "user", "content": "Search for `TODO` across the project."}], [{"name": "grep_search", "arguments": {"query": "TODO"}}]),
        ("easy", True, [{"role": "user", "content": "Show the git diff for `Makefile`."}], [{"name": "git_diff", "arguments": {"path": "Makefile"}}]),
        ("easy", True, [{"role": "user", "content": "Post 'Build is green!' to #deploys on Slack."}], [{"name": "send_slack", "arguments": {"channel": "#deploys", "text": "Build is green!"}}]),

        # --- 10 Parallel / Multi-arg dev calls ---
        ("medium", True, [{"role": "user", "content": "Read both `Cargo.toml` and `src/main.rs`."}], [{"name": "read_file", "arguments": {"path": "Cargo.toml"}}, {"name": "read_file", "arguments": {"path": "src/main.rs"}}]),
        ("medium", True, [{"role": "user", "content": "Check git status and also show the staged diff."}], [{"name": "git_status", "arguments": {}}, {"name": "git_diff", "arguments": {"staged": True}}]),
        ("medium", True, [{"role": "user", "content": "Search for `RMSNorm` in `models` and `LayerNorm` in `models`."}], [{"name": "grep_search", "arguments": {"query": "RMSNorm", "path": "models"}}, {"name": "grep_search", "arguments": {"query": "LayerNorm", "path": "models"}}]),
        ("medium", True, [{"role": "user", "content": "In `config.py`, replace `PORT = 8000` with `PORT = 8080`."}], [{"name": "edit_file", "arguments": {"path": "config.py", "target": "PORT = 8000", "replacement": "PORT = 8080"}}]),
        ("medium", True, [{"role": "user", "content": "List files in `src` and `tests`."}], [{"name": "list_dir", "arguments": {"path": "src"}}, {"name": "list_dir", "arguments": {"path": "tests"}}]),
        ("medium", True, [{"role": "user", "content": "Read lines 1-40 of `app.py` and lines 1-40 of `routes.py`."}], [{"name": "read_file", "arguments": {"path": "app.py", "start_line": 1, "end_line": 40}}, {"name": "read_file", "arguments": {"path": "routes.py", "start_line": 1, "end_line": 40}}]),
        ("medium", True, [{"role": "user", "content": "Fix the typo in `docs/guide.md`: change `teh` to `the`."}], [{"name": "edit_file", "arguments": {"path": "docs/guide.md", "target": "teh", "replacement": "the"}}]),
        ("medium", True, [{"role": "user", "content": "Show git diff for `router.py` and run `pytest -q`."}], [{"name": "git_diff", "arguments": {"path": "router.py"}}, {"name": "run_shell", "arguments": {"command": "pytest -q"}}]),
        ("medium", True, [{"role": "user", "content": "Read `package.json` and list the contents of `scripts`."}], [{"name": "read_file", "arguments": {"path": "package.json"}}, {"name": "list_dir", "arguments": {"path": "scripts"}}]),
        ("medium", True, [{"role": "user", "content": "Search for `use_cache` in `src` and read lines 100 to 150 of `src/engine.py`."}], [{"name": "grep_search", "arguments": {"query": "use_cache", "path": "src"}}, {"name": "read_file", "arguments": {"path": "src/engine.py", "start_line": 100, "end_line": 150}}]),

        # --- 10 Hard Multi-Turn Dev Chains (with prior tool_response) ---
        ("hard_multistep", True, [
            {"role": "user", "content": "Find where `compute_entropy` is defined and read lines 1 to 60 of that file."},
            {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "grep_search", "arguments": {"query": "def compute_entropy"}}}]},
            {"role": "tool", "content": "src/metrics.py:24: def compute_entropy(logits):"},
        ], [{"name": "read_file", "arguments": {"path": "src/metrics.py", "start_line": 1, "end_line": 60}}]),
        ("hard_multistep", True, [
            {"role": "user", "content": "Check git status; if `src/quant.py` is modified, show its diff."},
            {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "git_status", "arguments": {}}}]},
            {"role": "tool", "content": "On branch main\nChanges not staged for commit:\n\tmodified:   src/quant.py"},
        ], [{"name": "git_diff", "arguments": {"path": "src/quant.py"}}]),
        ("hard_multistep", True, [
            {"role": "user", "content": "Run pytest; if test_parse fails, read `tests/test_parse.py`."},
            {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "run_shell", "arguments": {"command": "pytest"}}}]},
            {"role": "tool", "content": "FAILED tests/test_parse.py::test_json_args - AssertionError: expected 2 calls"},
        ], [{"name": "read_file", "arguments": {"path": "tests/test_parse.py"}}]),
        ("hard_multistep", True, [
            {"role": "user", "content": "List `configs` and read whichever yaml file handles production."},
            {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "list_dir", "arguments": {"path": "configs"}}}]},
            {"role": "tool", "content": "dev.yaml\nprod_v2.yaml\nstaging.yaml"},
        ], [{"name": "read_file", "arguments": {"path": "configs/prod_v2.yaml"}}]),
        ("hard_multistep", True, [
            {"role": "user", "content": "Check `src/flags.py` and flip `DEBUG = True` to `DEBUG = False`."},
            {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "read_file", "arguments": {"path": "src/flags.py"}}}]},
            {"role": "tool", "content": "1: # Global flags\n2: DEBUG = True\n3: TIMEOUT = 30"},
        ], [{"name": "edit_file", "arguments": {"path": "src/flags.py", "target": "DEBUG = True", "replacement": "DEBUG = False"}}]),
        ("hard_multistep", True, [
            {"role": "user", "content": "Run the test suite and post the pass/fail summary to #ci."},
            {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "run_shell", "arguments": {"command": "pytest"}}}]},
            {"role": "tool", "content": "42 passed in 1.8s"},
        ], [{"name": "send_slack", "arguments": {"channel": "#ci", "text": "42 passed in 1.8s"}}]),
        ("hard_multistep", True, [
            {"role": "user", "content": "Find which file sets `MAX_RETRIES` and inspect lines 1 to 30 of it."},
            {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "grep_search", "arguments": {"query": "MAX_RETRIES"}}}]},
            {"role": "tool", "content": "lib/client.py:12: MAX_RETRIES = 3"},
        ], [{"name": "read_file", "arguments": {"path": "lib/client.py", "start_line": 1, "end_line": 30}}]),
        ("hard_multistep", True, [
            {"role": "user", "content": "List `migrations` and read the newest migration file."},
            {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "list_dir", "arguments": {"path": "migrations"}}}]},
            {"role": "tool", "content": "001_init.sql\n002_users.sql\n003_add_index.sql"},
        ], [{"name": "read_file", "arguments": {"path": "migrations/003_add_index.sql"}}]),
        ("hard_multistep", True, [
            {"role": "user", "content": "Check git status and if `README.md` and `setup.py` are modified, diff both."},
            {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "git_status", "arguments": {}}}]},
            {"role": "tool", "content": "modified: README.md\nmodified: setup.py"},
        ], [{"name": "git_diff", "arguments": {"path": "README.md"}}, {"name": "git_diff", "arguments": {"path": "setup.py"}}]),
        ("hard_multistep", True, [
            {"role": "user", "content": "Read `version.txt` and bump `1.2.3` to `1.2.4`."},
            {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "read_file", "arguments": {"path": "version.txt"}}}]},
            {"role": "tool", "content": "1.2.3"},
        ], [{"name": "edit_file", "arguments": {"path": "version.txt", "target": "1.2.3", "replacement": "1.2.4"}}]),

        # --- 10 Abstain / Irrelevant / Missing-Required-Arg Dev Cases ---
        ("abstain", False, [{"role": "user", "content": "Explain the difference between Cayley and Mobius maps on S^2."}], []),
        ("abstain", False, [{"role": "user", "content": "Send a Slack message saying 'Deploy complete'."}], []),  # missing channel!
        ("abstain", False, [{"role": "user", "content": "Book me a flight from Auckland to Tokyo next Tuesday."}], []),
        ("abstain", False, [{"role": "user", "content": "What is the time complexity of FlashAttention?"}], []),
        ("abstain", False, [{"role": "user", "content": "Edit my file to fix the bug."}], []),  # missing path/target/replacement!
        ("abstain", False, [{"role": "user", "content": "Order pizza for the team tonight."}], []),
        ("abstain", False, [{"role": "user", "content": "Write a haiku about rotary positional embeddings."}], []),
        ("abstain", False, [{"role": "user", "content": "Create a new AWS EC2 instance in us-west-2."}], []),
        ("abstain", False, [{"role": "user", "content": "Check my Google Calendar for tomorrow morning."}], []),
        ("abstain", False, [{"role": "user", "content": "Send an email to alice@example.com about the release."}], []),
    ]

    out = []
    for bucket, expect_tool, msgs, gold_calls in cases:
        blocks = [f"<tool_call>\n{json.dumps(c)}\n</tool_call>" for c in gold_calls]
        out.append({
            "bucket": bucket,
            "source": "local_dev_agent",
            "tools": dev_tools,
            "messages": msgs,
            "target_calls": gold_calls,
            "target_text": "\n".join(blocks) if expect_tool else "I cannot run a tool for that without the right tool or required parameters.",
            "expect_tool": expect_tool,
        })
    return out


def format_messages_for_openai(msgs: list[dict]) -> list[dict]:
    out = []
    tc_counter = 0
    last_tc_ids = []
    for m in msgs:
        role = m["role"]
        if role == "assistant" and "tool_calls" in m:
            tcs = []
            last_tc_ids = []
            for tc in m["tool_calls"]:
                tc_counter += 1
                tid = f"call_{tc_counter}"
                last_tc_ids.append(tid)
                fn = tc["function"]
                args = fn["arguments"]
                tcs.append({
                    "id": tid,
                    "type": "function",
                    "function": {
                        "name": fn["name"],
                        "arguments": json.dumps(args) if isinstance(args, dict) else str(args),
                    },
                })
            out.append({"role": "assistant", "content": "", "tool_calls": tcs})
        elif role == "tool":
            tid = last_tc_ids.pop(0) if last_tc_ids else f"call_{tc_counter}"
            out.append({"role": "tool", "tool_call_id": tid, "content": m["content"]})
        else:
            out.append({"role": role, "content": m["content"]})
    return out


def main():
    with open(EVAL_FILE) as f:
        eval_400 = [json.loads(line) for line in f]

    # Pick stratified 60-item slice (15 per bucket) for fast local M1 Pro teacher benchmark
    by_b = {}
    for row in eval_400:
        by_b.setdefault(row["bucket"], []).append(row)
    eval_60 = []
    for b in ("easy", "medium", "hard_multistep", "abstain"):
        eval_60.extend(by_b[b][:15])

    agent_40 = build_local_agent_prompts()
    with open(OUT_AGENT, "w") as f:
        for row in agent_40:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Starting local Neutrino-2 server on port {PORT}...")
    srv = subprocess.Popen(
        [FERMION_BIN, "serve", "neutrino-2", "--port", str(PORT), "--kv", "auto", "--effort", "low", "--temperature", "0"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        wait_for_server(PORT, timeout_s=180)
        print("Neutrino-2 server READY!")
        client = OpenAI(base_url=f"http://127.0.0.1:{PORT}/v1", api_key="fermion-local")

        # Part A: Benchmark Neutrino-2 (Zero-CoT effort=none) on stratified eval_60
        def run_suite(items, name, effort="none"):
            recs = []
            t0 = time.time()
            for i, it in enumerate(items):
                oa_msgs = format_messages_for_openai(it["messages"])
                ts = time.time()
                try:
                    resp = client.chat.completions.create(
                        model="neutrino-2",
                        messages=oa_msgs,
                        tools=it["tools"],
                        temperature=0.0,
                        max_tokens=384,
                        extra_body={"reasoning_effort": effort},
                    )
                    msg = resp.choices[0].message
                    pred_calls = extract_calls_from_response(msg)
                    ms = (time.time() - ts) * 1000.0
                    sc = score_calls(pred_calls, it)
                except Exception as e:
                    ms = (time.time() - ts) * 1000.0
                    sc = {"ast_ok": False, "name_ok": False}
                    print(f"  [{name}] ERR item {i}: {str(e)[:120]}")
                recs.append({"bucket": it["bucket"], "ast_ok": int(sc["ast_ok"]), "name_ok": int(sc["name_ok"]), "ms": ms})
                if (i + 1) % 15 == 0 or (i + 1) == len(items):
                    acc = np.mean([r["ast_ok"] for r in recs]) * 100
                    med_ms = np.median([r["ms"] for r in recs])
                    print(f"  [{name}] {i+1:2d}/{len(items)} ({time.time()-t0:.1f}s) | AST={acc:.1f}% | med={med_ms:.0f} ms/call")
            summary = {"suite": name, "effort": effort, "n": len(recs), "buckets": {}}
            for b in ("easy", "medium", "hard_multistep", "abstain"):
                sub = [r for r in recs if r["bucket"] == b]
                summary["buckets"][b] = {
                    "n": len(sub),
                    "ast_acc": round(float(np.mean([r["ast_ok"] for r in sub]) * 100), 2),
                    "name_acc": round(float(np.mean([r["name_ok"] for r in sub]) * 100), 2),
                    "median_ms": round(float(np.median([r["ms"] for r in sub])), 1),
                }
            summary["overall_ast_acc"] = round(float(np.mean([r["ast_ok"] for r in recs]) * 100), 2)
            summary["overall_name_acc"] = round(float(np.mean([r["name_ok"] for r in recs]) * 100), 2)
            summary["median_ms"] = round(float(np.median([r["ms"] for r in recs])), 1)
            summary["mean_ms"] = round(float(np.mean([r["ms"] for r in recs])), 1)
            return summary

        res_eval60 = run_suite(eval_60, "eval60_effort_low", effort="low")
        res_agent40 = run_suite(agent_40, "local_agent40_effort_low", effort="low")

        out = {"eval60_stratified": res_eval60, "local_agent40": res_agent40}
        with open(OUT_BENCH, "w") as f:
            json.dump(out, f, indent=2)
        print("\n=== NEUTRINO-2 TEACHER BENCHMARK ===")
        print(json.dumps(out, indent=2))
        print("DONE STEP 2 NEUTRINO-2 BENCHMARK")
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except Exception:
            srv.kill()
        print("Neutrino-2 server cleanly shut down.")


if __name__ == "__main__":
    main()
