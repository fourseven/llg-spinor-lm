"""
Step 4: Vierbein + Block-128 Walsh-Hadamard W4/W3 Quantization Audit on Real Tool-Calling AST
+ Calibrated `mean_entropy` Escalation Curve (for Local-to-Neutrino-2 / Cloud Routing).
"""

import argparse
import copy
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from train_student_arms import (
    DAlembertSpinorLoopGraft,
    attach_dalembert_graft,
    evaluate_arm,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def fwht_128(x: torch.Tensor) -> torch.Tensor:
    """Fast orthonormal block-128 Walsh-Hadamard transform along last dim (padded if needed)."""
    orig_k = x.shape[-1]
    pad = (128 - (orig_k % 128)) % 128
    if pad:
        x = F.pad(x, (0, pad))
    shape = x.shape[:-1]
    y = x.reshape(-1, x.shape[-1] // 128, 128).float()
    h = 1
    while h < 128:
        y = y.view(-1, y.shape[1], 128 // (2 * h), 2, h)
        a, b = y[..., 0, :], y[..., 1, :]
        y = torch.stack([a + b, a - b], dim=-2).reshape(-1, y.shape[1], 128)
        h *= 2
    y = y * (1.0 / math.sqrt(128.0))
    y = y.reshape(*shape, -1)
    return y[..., :orig_k] if pad else y


def collect_vierbein_rms(model, tok, calib_rows, n_calib=64):
    """Collect diagonal activation RMS per linear layer on real Zero-CoT tool prompts."""
    rms_sum = {}
    rms_cnt = {}
    hooks = []

    def make_hk(name):
        def hk(_m, inp, _out):
            x = inp[0].detach().float()
            s2 = x.pow(2).reshape(-1, x.shape[-1]).mean(dim=0)
            if name not in rms_sum:
                rms_sum[name] = s2
                rms_cnt[name] = 1
            else:
                rms_sum[name] = rms_sum[name] + s2
                rms_cnt[name] += 1
        return hk

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and "lm_head" not in name:
            hooks.append(mod.register_forward_hook(make_hk(name)))

    model.eval()
    with torch.no_grad():
        for row in calib_rows[:n_calib]:
            prompt = tok.apply_chat_template(
                row["messages"], tools=row["tools"], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            inp = tok(prompt, return_tensors="pt", truncation=True, max_length=768).to(DEVICE)
            model(**inp, use_cache=False)

    for h in hooks:
        h.remove()

    rms = {k: (rms_sum[k] / max(1, rms_cnt[k])).sqrt().clamp(1e-3, 1e3) for k in rms_sum}
    return rms


def fake_quant_group(w: torch.Tensor, bits: int = 4, group_size: int = 128) -> torch.Tensor:
    """Symmetric groupwise quantization along last dim."""
    out_f, in_f = w.shape
    pad = (group_size - (in_f % group_size)) % group_size
    wp = F.pad(w, (0, pad)) if pad else w
    g = wp.view(out_f, -1, group_size)
    qmax = (1 << (bits - 1)) - 1  # 7 for INT4, 3 for INT3
    scale = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-7) / float(qmax)
    q = torch.clamp(torch.round(g / scale), -qmax, qmax)
    dq = (q * scale).view(out_f, -1)
    return dq[:, :in_f] if pad else dq


def apply_quant_mode(model, orig_weights, rms_map, mode="raw_int4"):
    """Apply in-place simulated quantization: raw_int4, vf_int4, raw_int3, vf_int3."""
    bits = 4 if "int4" in mode else 3
    use_vf = mode.startswith("vf_")
    snrs = []
    with torch.no_grad():
        for name, mod in model.named_modules():
            if not isinstance(mod, nn.Linear) or name not in orig_weights:
                continue
            W = orig_weights[name].to(DEVICE).float()
            if use_vf and name in rms_map:
                d = rms_map[name].to(DEVICE).float()
                # Fisher Vierbein scaling + orthonormal Block-128 FWHT delocalization
                W_scaled = W * d.unsqueeze(0)
                W_rot = fwht_128(W_scaled)
                W_q_rot = fake_quant_group(W_rot, bits=bits, group_size=128)
                W_q = fwht_128(W_q_rot) / d.unsqueeze(0)
            else:
                W_q = fake_quant_group(W, bits=bits, group_size=128)
            err2 = (W - W_q).pow(2).mean().item()
            sig2 = W.pow(2).mean().item()
            snrs.append(10.0 * math.log10(max(sig2, 1e-12) / max(err2, 1e-12)))
            mod.weight.copy_(W_q.to(mod.weight.dtype))
    return round(float(np.mean(snrs)), 2)


def estimate_size_mb(model, bits: int) -> float:
    embed_params = 0
    linear_params = 0
    other_params = 0
    for name, p in model.named_parameters():
        n = p.numel()
        if "embed_tokens" in name or "lm_head" in name:
            embed_params += n
        elif p.ndim == 2:
            linear_params += n
        else:
            other_params += n
    # Tied embeddings in Qwen3-0.6B -> count unique params (4-bit embed + linear at `bits` + FP16 norms + scales)
    total_bytes = (
        embed_params * (4.25 / 8.0)
        + linear_params * ((bits + 0.125) / 8.0)
        + other_params * 2.0
    )
    return round(total_bytes / (1024 * 1024), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="ckpt_sft_lora")
    args, _ = ap.parse_known_args()

    tok = AutoTokenizer.from_pretrained(args.ckpt)
    with open("eval_tool_400.jsonl") as f:
        eval_data = [json.loads(line) for line in f]
    agent_40 = []
    if os.path.exists("local_agent_suite_40.jsonl"):
        with open("local_agent_suite_40.jsonl") as f:
            agent_40 = [json.loads(line) for line in f]
    with open("train_tool_10k.jsonl") as f:
        calib_rows = [json.loads(line) for _, line in zip(range(80), f)]

    model = AutoModelForCausalLM.from_pretrained(args.ckpt, torch_dtype=torch.float16).to(DEVICE).eval()
    graft = None
    hook = None
    graft_path = os.path.join(args.ckpt, "dalembert_graft.pt")
    if os.path.exists(graft_path):
        graft = DAlembertSpinorLoopGraft(d_model=model.config.hidden_size, n_heads=48, n_ticks=6, hidden_mlp=256).to(DEVICE)
        graft.load_state_dict(torch.load(graft_path, map_location=DEVICE))
        graft.eval()
        hook = attach_dalembert_graft(model, graft, layer_idx=13)
        print(f"Loaded D'Alembert S^2 graft from {graft_path}")

    print("Collecting Fisher Vierbein activation RMS on 64 tool prompts...")
    rms_map = collect_vierbein_rms(model, tok, calib_rows, n_calib=64)
    orig_weights = {
        name: mod.weight.detach().cpu().clone()
        for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear) and "lm_head" not in name
    }

    quant_results = {}
    if agent_40:
        res_ag_fp16, _ = evaluate_arm(model, tok, agent_40, label=f"{os.path.basename(args.ckpt)}_fp16_agent40", graft=graft)
        quant_results["fp16_agent40"] = res_ag_fp16
        print(f"  [fp16_agent40] AST={res_ag_fp16['overall_ast_acc']:5.2f}% | Name={res_ag_fp16['overall_name_acc']:5.2f}%")

    for mode, bits in [("raw_int4", 4), ("vf_int4", 4), ("raw_int3", 3), ("vf_int3", 3)]:
        snr = apply_quant_mode(model, orig_weights, rms_map, mode=mode)
        size_mb = estimate_size_mb(model, bits)
        res, recs = evaluate_arm(model, tok, eval_data, label=f"{os.path.basename(args.ckpt)}_{mode}", graft=graft)
        res["weight_snr_db"] = snr
        res["est_size_mb"] = size_mb
        if agent_40 and mode in ("vf_int4", "vf_int3"):
            res_ag, _ = evaluate_arm(model, tok, agent_40, label=f"{os.path.basename(args.ckpt)}_{mode}_agent40", graft=graft)
            res["agent40_ast_acc"] = res_ag["overall_ast_acc"]
            res["agent40_buckets"] = res_ag["buckets"]
        quant_results[mode] = res
        print(
            f"  [{mode:8s}] size~{size_mb:5.1f} MB | SNR={snr:5.2f} dB | "
            f"AST={res['overall_ast_acc']:5.2f}% | EntAUROC={res['entropy_error_auroc']:.4f} | "
            f"Sel@20%={res['selective_acc']['esc_20pct_kept_acc']:5.2f}%"
        )

    if hook is not None:
        hook.remove()

    with open("quant_and_escalation.json", "w") as f:
        json.dump(quant_results, f, indent=2)
    print("DONE STEP 4 QUANT AND ESCALATION")


if __name__ == "__main__":
    main()
