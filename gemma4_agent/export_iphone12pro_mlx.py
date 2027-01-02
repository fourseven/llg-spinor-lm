"""
Export an iPhone 12 Pro (6 GB RAM) sized MLX Gemma 4 E2B build (~2.1-2.3 GB on disk, <2.6 GB peak Metal)
that stays 100% compatible with stock `mlx_vlm.load` / `mlx-swift` (Audio + Vision + Text intact!):
  - language_model core & vocab_embed : 4-bit (group_size=64)
  - audio_tower & vision_tower        : 4-bit (group_size=64)  [saves ~690 MB vs BF16!]
  - embed_tokens_per_layer (PLE)      : 2-bit (group_size=64)  [saves ~615 MB vs 4-bit!]
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx_vlm
from mlx_vlm.utils import load_model, save_config, save_weights
import torch
from peft import PeftModel
from transformers import Gemma4ForConditionalGeneration

ROOT = Path("/Users/mathew/Development/llg-spinor-lm/gemma4_agent")
STOCK_MLX = ROOT / "stock_mlx_4bit"
MODEL_ID = "google/gemma-4-E2B-it"


def iphone12pro_quant_predicate(path: str, m: nn.Module):
    if not hasattr(m, "to_quantized"):
        return False
    # Check last dim divisible by 64 for clean affine quantization
    w = getattr(m, "weight", None)
    if w is None or (w.shape[-1] % 64 != 0):
        return False
    if "embed_tokens_per_layer" in path:
        return {"group_size": 64, "bits": 2, "mode": "affine"}
    if "router" in path:
        return {"group_size": 64, "bits": 8, "mode": "affine"}
    return {"group_size": 64, "bits": 4, "mode": "affine"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=str(ROOT / "gemma4_tool_lora"))
    ap.add_argument("--out", default=str(ROOT / "ft_iphone12pro_mlx"))
    args = ap.parse_args()

    adapter_dir = Path(args.adapter)
    mlx_out = Path(args.out)
    merged_dir = ROOT / f"_tmp_iphone_{mlx_out.name}"

    t0 = time.time()
    print(f"Merging {adapter_dir} into cached BF16 {MODEL_ID}...")
    base = Gemma4ForConditionalGeneration.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cpu")
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()

    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_dir))
    for fname in ("processor_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
        src = STOCK_MLX / fname
        if src.exists():
            shutil.copy2(src, merged_dir / fname)
    del merged, base

    print("Loading BF16 model into MLX and applying mixed 4-bit core/audio + 2-bit PLE quantization...")
    model = load_model(merged_dir, lazy=False)
    config_dict = json.loads((merged_dir / "config.json").read_text())
    quant_cfg = {"group_size": 64, "bits": 4, "mode": "affine"}

    def tracking_predicate(path, m):
        res = iphone12pro_quant_predicate(path, m)
        if isinstance(res, dict) and (res["bits"] != 4 or res["group_size"] != 64):
            quant_cfg[path] = {"group_size": res["group_size"], "bits": res["bits"]}
        return res

    nn.quantize(model, group_size=64, bits=4, mode="affine", class_predicate=tracking_predicate)
    mx.eval(model.parameters())

    config_dict["quantization"] = quant_cfg
    config_dict["quantization_config"] = quant_cfg

    if mlx_out.exists():
        shutil.rmtree(mlx_out)
    mlx_out.mkdir(parents=True, exist_ok=True)
    save_weights(str(mlx_out), model)
    save_config(config_dict, str(mlx_out / "config.json"))
    for fname in ("processor_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
        src = STOCK_MLX / fname
        if src.exists():
            shutil.copy2(src, mlx_out / fname)

    s2_npz = adapter_dir / "gemma4_s2_graft.npz"
    if s2_npz.exists():
        shutil.copy2(s2_npz, mlx_out / "gemma4_s2_graft.npz")

    shutil.rmtree(merged_dir)
    size_mb = sum(f.stat().st_size for f in mlx_out.rglob("*") if f.is_file()) / (1024 * 1024)
    print(f"DONE! Exported iPhone 12 Pro MLX build -> {mlx_out} ({size_mb:.1f} MB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
