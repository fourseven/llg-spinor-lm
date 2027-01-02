"""Canonical Google Gemma 4 tool-call parser, formatter, and strict AST scorer.

Gemma 4 canonical syntax:
  <|tool_call>call:exa_search{num_results:5,query:<|"|>Gemma 4 iOS<|"|>}<tool_call|>
"""

import json
import re
from typing import Any

GEMMA_TC_RE = re.compile(r"<\|tool_call>\s*call:([A-Za-z0-9_.\-]+)\s*(\{.*?\})\s*<tool_call\|>", flags=re.S)
THOUGHT_RE = re.compile(r"<\|channel>thought.*?<channel\|>\s*", flags=re.S)


def _gemma_val_to_str(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "null"
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, str):
        return f'<|"|>{v}<|"|>'
    if isinstance(v, list):
        return "[" + ",".join(_gemma_val_to_str(x) for x in v) + "]"
    if isinstance(v, dict):
        items = ",".join(f"{k}:{_gemma_val_to_str(val)}" for k, val in sorted(v.items()))
        return "{" + items + "}"
    return f'<|"|>{str(v)}<|"|>'


def format_gemma4_tool_calls(calls: list[dict]) -> str:
    """Format a list of {name, arguments} dicts into canonical Gemma 4 <|tool_call> blocks."""
    out = []
    for c in calls:
        args = c.get("arguments", {})
        if not isinstance(args, dict):
            args = {}
        arg_str = _gemma_val_to_str(args)
        out.append(f"<|tool_call>call:{c['name']}{arg_str}<tool_call|>")
    return "".join(out)


def _parse_gemma_value(s: str, pos: int):
    """Recursive descent parser for Gemma 4's <|"|> unquoted-key dict syntax."""
    n = len(s)
    while pos < n and s[pos].isspace():
        pos += 1
    if pos >= n:
        return None, pos

    # Gemma string delimited by <|"|> ... <|"|>
    if s.startswith('<|"|>', pos):
        end = s.find('<|"|>', pos + 5)
        if end == -1:
            return s[pos + 5:], n
        return s[pos + 5:end], end + 5

    # Standard JSON double-quoted string fallback
    if s[pos] == '"':
        i = pos + 1
        buf = []
        while i < n:
            ch = s[i]
            if ch == "\\" and i + 1 < n:
                nxt = s[i + 1]
                buf.append({"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\"}.get(nxt, nxt))
                i += 2
            elif ch == '"':
                return "".join(buf), i + 1
            else:
                buf.append(ch)
                i += 1
        return "".join(buf), n

    # Object {k:v, ...}
    if s[pos] == "{":
        pos += 1
        obj = {}
        while pos < n:
            while pos < n and s[pos].isspace():
                pos += 1
            if pos < n and s[pos] == "}":
                return obj, pos + 1
            # Parse key (either <|"|>key<|"|>, "key", or bare identifier)
            if s.startswith('<|"|>', pos) or s[pos] == '"':
                key, pos = _parse_gemma_value(s, pos)
                key = str(key)
            else:
                kstart = pos
                while pos < n and s[pos] not in ":}, \t\n\r":
                    pos += 1
                key = s[kstart:pos].strip()
            while pos < n and s[pos].isspace():
                pos += 1
            if pos < n and s[pos] == ":":
                pos += 1
            val, pos = _parse_gemma_value(s, pos)
            if key:
                obj[key] = val
            while pos < n and s[pos].isspace():
                pos += 1
            if pos < n and s[pos] == ",":
                pos += 1
            elif pos < n and s[pos] == "}":
                return obj, pos + 1
            else:
                break
        return obj, pos

    # Array [v, ...]
    if s[pos] == "[":
        pos += 1
        arr = []
        while pos < n:
            while pos < n and s[pos].isspace():
                pos += 1
            if pos < n and s[pos] == "]":
                return arr, pos + 1
            val, pos = _parse_gemma_value(s, pos)
            arr.append(val)
            while pos < n and s[pos].isspace():
                pos += 1
            if pos < n and s[pos] == ",":
                pos += 1
            elif pos < n and s[pos] == "]":
                return arr, pos + 1
            else:
                break
        return arr, pos

    # Primitive (true / false / null / number / bare token)
    start = pos
    while pos < n and s[pos] not in ",}] \t\n\r":
        pos += 1
    tok = s[start:pos]
    low = tok.lower()
    if low == "true":
        return True, pos
    if low == "false":
        return False, pos
    if low == "null" or low == "none":
        return None, pos
    try:
        return int(tok), pos
    except ValueError:
        try:
            return float(tok), pos
        except ValueError:
            return tok, pos


def parse_gemma4_tool_calls(text: str) -> list[dict]:
    """Parse Gemma 4 <|tool_call>call:name{...}<tool_call|> blocks into [{name, arguments}]."""
    if not text:
        return []
    clean = THOUGHT_RE.sub("", text)
    calls = []
    for m in GEMMA_TC_RE.finditer(clean):
        name = m.group(1).strip()
        raw_args = m.group(2).strip()
        try:
            args, _ = _parse_gemma_value(raw_args, 0)
            if isinstance(args, dict):
                calls.append({"name": name, "arguments": args})
        except Exception:
            continue
    return calls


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


def score_gemma4_prediction(pred_text: str, item: dict) -> dict:
    pred_calls = parse_gemma4_tool_calls(pred_text)
    if not item["expect_tool"]:
        ok = len(pred_calls) == 0
        return {"ast_ok": ok, "name_ok": ok, "json_ok": True, "n_pred": len(pred_calls)}
    gold = item["target_calls"]
    has_tag = "<|tool_call>" in pred_text
    json_ok = (len(pred_calls) > 0) if has_tag else False
    name_ok = sorted(c["name"].strip().lower() for c in pred_calls) == sorted(c["name"].strip().lower() for c in gold)
    ast_ok = sorted(canonical_call(c) for c in pred_calls) == sorted(canonical_call(c) for c in gold)
    return {"ast_ok": ast_ok, "name_ok": name_ok, "json_ok": json_ok, "n_pred": len(pred_calls)}


def prepare_gemma4_messages(msgs: list[dict]) -> list[dict]:
    """Ensure tool messages include `name` (required by Gemma 4's chat_template.jinja)."""
    out = []
    last_tool_names = []
    for m in msgs:
        role = m["role"]
        if role == "assistant" and "tool_calls" in m:
            last_tool_names = [tc["function"]["name"] for tc in m["tool_calls"]]
            out.append(m)
        elif role == "tool":
            tname = m.get("name") or (last_tool_names.pop(0) if last_tool_names else "tool")
            out.append({"role": "tool", "name": tname, "content": m["content"]})
        else:
            out.append(m)
    return out


if __name__ == "__main__":
    sample = [
        {"name": "exa_search", "arguments": {"query": 'Gemma 4 "iOS" test', "num_results": 5, "include_domains": ["arxiv.org", "github.com"], "live": True}},
        {"name": "calendar_create_event", "arguments": {"title": "Dentist", "nested": {"remind": True, "mins": 15}}},
    ]
    rendered = format_gemma4_tool_calls(sample)
    parsed = parse_gemma4_tool_calls(rendered)
    assert [canonical_call(c) for c in sample] == [canonical_call(c) for c in parsed], (sample, parsed)
    print("Gemma 4 parser/formatter round-trip OK:", rendered)
