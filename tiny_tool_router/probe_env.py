import subprocess, sys
for pkg in ("datasets", "peft", "accelerate"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import torch, transformers
print("GPU:", torch.cuda.get_device_name(0), "VRAM:", round(torch.cuda.get_device_properties(0).total_memory/1e9, 1), "GB")
print("transformers:", transformers.__version__)
from transformers import AutoConfig, AutoTokenizer
for mid in ["Qwen/Qwen3-0.6B", "Qwen/Qwen2.5-0.5B-Instruct"]:
    try:
        cfg = AutoConfig.from_pretrained(mid)
        tok = AutoTokenizer.from_pretrained(mid)
        print(mid, "OK | layers:", cfg.num_hidden_layers, "d:", cfg.hidden_size, "vocab:", cfg.vocab_size, "has_chat_tmpl:", bool(tok.chat_template))
    except Exception as e:
        print(mid, "ERR:", e)

from datasets import load_dataset
for ds_id, cfg_name in [
    ("NousResearch/hermes-function-calling-v1", "func_calling_singleturn"),
    ("NousResearch/hermes-function-calling-v1", "func_calling"),
    ("glaiveai/glaive-function-calling-v2", None),
    ("Salesforce/xlam-function-calling-60k", None),
    ("interstellarninja/hermes_reasoning_tool_use", None),
    ("ToolBench/ToolBench", None),
    ("argilla/apigen-function-calling", None),
    ("BitAgent/tool_calling", None),
]:
    try:
        ds = load_dataset(ds_id, cfg_name, split="train[:5]") if cfg_name else load_dataset(ds_id, split="train[:5]")
        print("DS OK:", ds_id, cfg_name, "cols:", ds.column_names)
    except Exception as e:
        print("DS ERR:", ds_id, cfg_name, str(e)[:120])
