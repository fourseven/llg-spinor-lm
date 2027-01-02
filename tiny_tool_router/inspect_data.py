import json
from datasets import load_dataset
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")

# 1. Inspect Qwen3-0.6B native tool-call chat template (Zero-CoT: enable_thinking=False)
sample_tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}},
                "required": ["city"],
            },
        },
    }
]
msgs = [
    {"role": "user", "content": "What's the weather in Auckland in celsius?"},
    {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Auckland", "unit": "c"}}}]},
]
rendered = tok.apply_chat_template(msgs, tools=sample_tools, tokenize=False, enable_thinking=False)
print("=== QWEN3 NATIVE TOOL TEMPLATE ===")
print(rendered)

# 2. Inspect dataset formats
ds_api = load_dataset("argilla/apigen-function-calling", split="train[:3]")
print("\n=== APIGEN SAMPLE 0 ===")
print(json.dumps({k: str(v)[:300] for k, v in ds_api[0].items()}, indent=2))

ds_hr = load_dataset("interstellarninja/hermes_reasoning_tool_use", split="train[:3]")
print("\n=== HERMES REASONING SAMPLE 0 ===")
print("keys:", ds_hr[0].keys())
print("scenario_category:", ds_hr[0]["scenario_category"], "| category:", ds_hr[0]["category"], "| task:", ds_hr[0]["task"])
print("tools[:300]:", str(ds_hr[0]["tools"])[:300])
for m in ds_hr[0]["conversations"][:4]:
    print("  msg:", m.get("from"), "->", str(m.get("value"))[:220])

ds_gl = load_dataset("glaiveai/glaive-function-calling-v2", split="train[:3]")
print("\n=== GLAIVE SAMPLE 0 ===")
print("system[:250]:", ds_gl[0]["system"][:250])
print("chat[:400]:", ds_gl[0]["chat"][:400])
