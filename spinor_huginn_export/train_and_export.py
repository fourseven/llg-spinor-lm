"""Train & export SpinorOptMem v2: Qwen3-0.6B + R17 Huginn Euclidean Looped Graft (Layer 13)
trained on 4,000 Zero-CoT Glaive/xlam + 2x-upweighted curated mobile-agent examples (proper nouns,
multi-turn pronoun follow-ups, OptMem, relative-date iOS tools, clean direct chat).

Exports:
  - `/content/export_fp16/` : merged FP16 Qwen3-0.6B backbone + tokenizer
  - `/content/export_fp16/huginn_graft.safetensors` : exact FP32 Layer-13 Huginn graft weights (2.2 MB)
  - `/content/export_fp16/parity_check.npz` : deterministic PyTorch input/output hidden tensors for MLX parity
  - `/content/metrics.json` : eval_tool_400 + local_agent_suite_40 + mobile_eval_50 (R=2, 6, 12 + adaptive halt)
"""

import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from spinor_huginn_export.graft import HuginnEuclideanLoopGraft
from spinor_huginn_export.mobile_agent_data import build_mobile_eval_50, build_mobile_train_examples
from tiny_tool_router.build_dataset_and_baseline import build_datasets
from tiny_tool_router.train_student_arms import (
    DEVICE,
    MODEL_ID,
    SEED,
    attach_dalembert_graft,
    collate_batch,
    encode_dataset,
    evaluate_arm,
    set_seed,
)

EPOCHS = 1
MICRO_BS = 2
GRAD_ACCUM = 8
LR = 2e-4
LAMBDA_EQ = 0.05
MAX_BASE_TRAIN = 4000
MOBILE_REPEAT = 2  # ~690 mobile-agent rows alongside 4,000 general tool rows (~15% mix)


def main():
    t0 = time.monotonic()
    set_seed(SEED)
    print(f"SpinorOptMem v2 Huginn Export | GPU={torch.cuda.get_device_name()}", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    with open("tiny_tool_router/results/eval_tool_400.jsonl") as f:
        eval_400 = [json.loads(line) for line in f]
    with open("tiny_tool_router/results/local_agent_suite_40.jsonl") as f:
        agent_40 = [json.loads(line) for line in f]
    mobile_eval_50 = build_mobile_eval_50()

    # Build zero-overlap general train stream + mobile-agent stream
    base_train, _ = build_datasets(tok)
    eval_qs = {
        (it["messages"][-1]["content"] if it["messages"] else "").strip().lower()
        for it in (eval_400 + agent_40 + mobile_eval_50)
    }
    base_clean = [
        r for r in base_train
        if (r["messages"][-1]["content"] if r["messages"] else "").strip().lower() not in eval_qs
    ]
    random.seed(SEED)
    random.shuffle(base_clean)
    base_subset = base_clean[:MAX_BASE_TRAIN]

    mobile_train = build_mobile_train_examples(seed=SEED)
    # Double-check zero overlap
    mobile_train = [
        r for r in mobile_train
        if (r["messages"][-1]["content"] if r["messages"] else "").strip().lower() not in eval_qs
    ]

    combined_train = base_subset + (mobile_train * MOBILE_REPEAT)
    random.seed(SEED)
    random.shuffle(combined_train)
    encoded_train = encode_dataset(combined_train, tok)
    print(
        f"Dataset ready: {len(base_subset)} base + {len(mobile_train)}x{MOBILE_REPEAT} mobile "
        f"-> {len(encoded_train)} encoded train examples | mobile_eval_50={len(mobile_eval_50)}",
        flush=True,
    )

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16).to(DEVICE)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    graft = HuginnEuclideanLoopGraft(
        d_model=model.config.hidden_size,
        n_heads=48,
        n_ticks=6,
        hidden_mlp=256,
        huginn_mode=True,
        max_pre=6,
        r_bptt=2,
    ).to(DEVICE)
    hook_handle = attach_dalembert_graft(model, graft, layer_idx=13)

    param_groups = [
        {"params": [p for p in model.parameters() if p.requires_grad], "lr": LR, "weight_decay": 0.01},
        {"params": list(graft.parameters()), "lr": LR * 2.5, "weight_decay": 0.01},
    ]
    opt = torch.optim.AdamW(param_groups)
    total_opt_steps = max(1, (len(encoded_train) // (MICRO_BS * GRAD_ACCUM)) * EPOCHS)
    sched = get_cosine_schedule_with_warmup(
        opt, num_warmup_steps=max(10, total_opt_steps // 15), num_training_steps=total_opt_steps
    )
    scaler = torch.amp.GradScaler("cuda")

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t_tr = time.monotonic()
    opt_step = 0
    last_ce = 0.0

    for _ep in range(EPOCHS):
        order = list(range(len(encoded_train)))
        random.shuffle(order)
        model.train()
        graft.train()
        opt.zero_grad(set_to_none=True)
        run_ce, run_eq, n_acc = 0.0, 0.0, 0
        for s_i in range(0, len(order) - MICRO_BS + 1, MICRO_BS):
            batch = [encoded_train[k] for k in order[s_i : s_i + MICRO_BS]]
            input_ids, attn_mask, labels = collate_batch(batch, pad_id)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
                ce_loss = out.loss
                eq_loss = torch.tensor(0.0, device=DEVICE)
                if graft.last_eq_vel is not None:
                    tgt_mask = (labels != -100).float()
                    if tgt_mask.sum() > 0:
                        eq_loss = (graft.last_eq_vel.pow(2) * tgt_mask).sum() / tgt_mask.sum()
                loss = (ce_loss + LAMBDA_EQ * eq_loss) / GRAD_ACCUM

            scaler.scale(loss).backward()
            run_ce += float(ce_loss.item())
            run_eq += float(eq_loss.item())
            n_acc += 1
            if n_acc == GRAD_ACCUM:
                scaler.unscale_(opt)
                all_p = [p for g in param_groups for p in g["params"]]
                torch.nn.utils.clip_grad_norm_(all_p, 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                last_ce = run_ce / n_acc
                if opt_step % 50 == 0 or opt_step == total_opt_steps:
                    z_mean = float(torch.nn.functional.softplus(graft.raw_zeeman.detach()).mean().item())
                    print(
                        f"  [step {opt_step:3d}/{total_opt_steps}] CE={last_ce:.4f} | "
                        f"EqVel={run_eq/n_acc:.5f} | z={z_mean:.3f} | {time.monotonic()-t_tr:.0f}s",
                        flush=True,
                    )
                run_ce, run_eq, n_acc = 0.0, 0.0, 0

    torch.cuda.synchronize()
    train_s = round(time.monotonic() - t_tr, 1)
    peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)

    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    hook_handle.remove()
    merged = model.merge_and_unload().half().to(DEVICE).eval()
    graft.eval()
    hook_handle = attach_dalembert_graft(merged, graft, layer_idx=13)

    # Evaluate mobile_eval_50 (R=6 and adaptive R<=12 eps=0.08), agent_40 (R=6, R=12), eval_400 (R=6, adaptive eps=0.08)
    metrics = {
        "train_s": train_s,
        "peak_mb": peak_mb,
        "opt_steps": opt_step,
        "final_train_ce": round(last_ce, 4),
        "zeeman_mean": round(float(torch.nn.functional.softplus(graft.raw_zeeman.detach()).mean().item()), 4),
        "n_base_train": len(base_subset),
        "n_mobile_train": len(mobile_train),
        "mobile_repeat": MOBILE_REPEAT,
    }

    graft.n_ticks = 6
    m50_r6, m50_recs = evaluate_arm(merged, tok, mobile_eval_50, label="mobile50_R6", graft=graft, halt_eps=None, eval_bs=4)
    m50_buckets = {}
    for b in sorted({r["bucket"] for r in m50_recs}):
        sub = [r for r in m50_recs if r["bucket"] == b]
        m50_buckets[b] = {
            "n": len(sub),
            "ast_acc": round(float(np.mean([r["ast_ok"] for r in sub]) * 100), 2),
            "name_acc": round(float(np.mean([r["name_ok"] for r in sub]) * 100), 2),
        }
    m50_r6["mobile_buckets"] = m50_buckets
    metrics["mobile_eval_50_R6"] = m50_r6
    print(f"  [mobile_eval_50 R=6] AST={m50_r6['overall_ast_acc']:.2f}% Name={m50_r6['overall_name_acc']:.2f}%", flush=True)
    for b, v in m50_buckets.items():
        print(f"    bucket {b:18s}: AST={v['ast_acc']:5.1f}% Name={v['name_acc']:5.1f}% (n={v['n']})", flush=True)

    graft.n_ticks = 12
    m50_adapt, _ = evaluate_arm(merged, tok, mobile_eval_50, label="mobile50_R12_eps0.08", graft=graft, halt_eps=0.08, eval_bs=4)
    metrics["mobile_eval_50_R12_eps008"] = m50_adapt
    print(f"  [mobile_eval_50 R<=12 eps=0.08] AST={m50_adapt['overall_ast_acc']:.2f}% Name={m50_adapt['overall_name_acc']:.2f}% avg_ticks={m50_adapt.get('avg_halt_steps')}", flush=True)

    graft.n_ticks = 12
    ag40_r12, _ = evaluate_arm(merged, tok, agent_40, label="agent40_R12", graft=graft, halt_eps=None, eval_bs=8)
    metrics["agent_40_R12"] = ag40_r12
    print(f"  [agent_40 R=12] AST={ag40_r12['overall_ast_acc']:.2f}% Name={ag40_r12['overall_name_acc']:.2f}%", flush=True)

    graft.n_ticks = 12
    e400_adapt, _ = evaluate_arm(merged, tok, eval_400, label="eval400_R12_eps0.08", graft=graft, halt_eps=0.08, eval_bs=8)
    metrics["eval_400_R12_eps008"] = e400_adapt
    print(f"  [eval_400 R<=12 eps=0.08] AST={e400_adapt['overall_ast_acc']:.2f}% Name={e400_adapt['overall_name_acc']:.2f}% avg_ticks={e400_adapt.get('avg_halt_steps')}", flush=True)

    # Save exact export artifacts
    export_dir = Path("/content/export_fp16")
    export_dir.mkdir(parents=True, exist_ok=True)
    hook_handle.remove()
    merged.cpu().save_pretrained(export_dir, safe_serialization=True)
    tok.save_pretrained(export_dir)

    graft_cpu = graft.float().cpu().eval()
    graft_sd = {k: v.contiguous() for k, v in graft_cpu.state_dict().items()}
    save_file(graft_sd, str(export_dir / "huginn_graft.safetensors"))

    # Deterministic PyTorch parity check fixture (for exact MLX Python + Swift verification!)
    torch.manual_seed(1234)
    h_in = torch.randn(1, 4, model.config.hidden_size, dtype=torch.float32)
    graft_cpu.n_ticks = 6
    graft_cpu.halt_eps = None
    with torch.no_grad():
        h_out_r6 = graft_cpu(h_in)
    graft_cpu.n_ticks = 12
    graft_cpu.halt_eps = 0.08
    graft_cpu.last_halt_steps = []
    with torch.no_grad():
        h_out_adapt = graft_cpu(h_in)
    np.savez(
        export_dir / "parity_check.npz",
        h_in=h_in.numpy(),
        h_out_r6=h_out_r6.numpy(),
        h_out_adapt=h_out_adapt.numpy(),
    )

    metrics["wall_s"] = round(time.monotonic() - t0, 1)
    Path("/content/metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"EXPORT COMPLETE in {metrics['wall_s']}s -> {export_dir}", flush=True)


if __name__ == "__main__":
    main()
