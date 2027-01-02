import subprocess, sys
for pkg in ("datasets", "peft", "accelerate", "bitsandbytes"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import torch, transformers
print("GPU:", torch.cuda.get_device_name(0), "VRAM:", round(torch.cuda.get_device_properties(0).total_memory/1e9, 1), "GB")
print("transformers:", transformers.__version__, "| bf16:", torch.cuda.is_bf16_supported())

from transformers import AutoProcessor, AutoConfig
MID = "google/gemma-4-E2B-it"
cfg = AutoConfig.from_pretrained(MID)
proc = AutoProcessor.from_pretrained(MID)
tok = proc.tokenizer

tools = [{
    "type": "function",
    "function": {
        "name": "exa_search",
        "description": "Search the web using Exa semantic search",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "num_results": {"type": "integer", "description": "Number of results"},
            },
            "required": ["query"],
        },
    },
}]
msgs = [
    {"role": "user", "content": "Search Exa for recent Gemma 4 iOS quantization benchmarks."},
    {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "exa_search", "arguments": {"query": "Gemma 4 iOS quantization benchmarks", "num_results": 5}}}]},
    {"role": "tool", "name": "exa_search", "content": '{"results": [{"title": "Gemma 4 on iOS", "snippet": "E2B runs at 45 tok/s."}]}'},
]
for think in (False, True):
    print(f"\n=== enable_thinking={think} (generation prompt) ===")
    s = tok.apply_chat_template(msgs[:1], tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=think)
    print(s)

print("\n=== FULL MULTI-TURN RENDER (enable_thinking=False) ===")
s_full = tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False)
print(s_full)
