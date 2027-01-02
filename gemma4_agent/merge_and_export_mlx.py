"""
Merge frozen-audio LoRA adapter cleanly into locally cached BF16 `google/gemma-4-E2B-it`
(preserving `audio_tower` + `vision_tower` 100% untouched!) and convert to 4-bit MLX via `mlx_vlm.convert`.
Copies `gemma4_s2_graft.npz` automatically if present inside the adapter dir.
"""

import argparse
import shutil
import time
from pathlib import Path

import mlx_vlm
import torch
from peft import PeftModel
from transformers import Gemma4ForConditionalGeneration

ROOT = Path("/Users/mathew/Development/llg-spinor-lm/gemma4_agent")
STOCK_MLX = ROOT / "stock_mlx_4bit"
MODEL_ID = "google/gemma-4-E2B-it"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=str(ROOT / "gemma4_tool_lora"))
    ap.add_argument("--out", default=str(ROOT / "ft_mlx_4bit"))
    args = ap.parse_args()

    adapter_dir = Path(args.adapter)
    mlx_out = Path(args.out)
    merged_dir = ROOT / f"_tmp_merged_{mlx_out.name}"

    t0 = time.time()
    print(f"Loading cached BF16 {MODEL_ID} on CPU...")
    base = Gemma4ForConditionalGeneration.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cpu")

    print(f"Merging frozen-audio LoRA adapter from {adapter_dir}...")
    peft_model = PeftModel.from_pretrained(base, str(adapter_dir))
    merged = peft_model.merge_and_unload()

    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving merged BF16 multimodal checkpoint to {merged_dir} ({time.time()-t0:.1f}s)...")
    merged.save_pretrained(str(merged_dir))
    for fname in ("processor_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"):
        src = STOCK_MLX / fname
        if src.exists():
            shutil.copy2(src, merged_dir / fname)
    del merged, peft_model, base

    if mlx_out.exists():
        shutil.rmtree(mlx_out)
    print(f"Converting merged BF16 -> 4-bit MLX (preserving audio_tower + vision_tower) at {mlx_out}...")
    mlx_vlm.convert(
        hf_path=str(merged_dir),
        mlx_path=str(mlx_out),
        quantize=True,
        q_bits=4,
        q_group_size=64,
    )
    # Copy S^2 graft weights if present!
    s2_npz = adapter_dir / "gemma4_s2_graft.npz"
    if s2_npz.exists():
        shutil.copy2(s2_npz, mlx_out / "gemma4_s2_graft.npz")
        print(f"Copied Mars-v4 S^2 graft weights -> {mlx_out / 'gemma4_s2_graft.npz'}")

    shutil.rmtree(merged_dir)
    size_mb = sum(f.stat().st_size for f in mlx_out.rglob("*") if f.is_file()) / (1024 * 1024)
    print(f"DONE! Exported {mlx_out} ({size_mb:.1f} MB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
