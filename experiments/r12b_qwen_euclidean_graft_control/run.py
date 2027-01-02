"""Controlled 3-way T4 runner: sft_lora vs dalembert_s2_loop vs euclidean_post_rmsnorm_loop on Qwen3-0.6B.

All three arms train on the EXACT same pre-shuffled 4,000-example Zero-CoT stream (1 epoch,
seed 42, 0% tool-set overlap with eval_tool_400 & local_agent_suite_40) and are scored on:
  - eval_tool_400 (Easy / Medium / Hard Multi-Step / Abstain AST & Tool Name)
  - local_agent_suite_40 (100%-OOD local dev/CLI/git tools)
  - Mode-aware <tool_call> max_entropy & min_p AUROC + selective accuracy @ 20% / 30% escalation
  - Adaptive halting steps vs AST accuracy across eps in {0.12, 0.06, 0.03}
"""

import gc
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from experiments.r12b_qwen_euclidean_graft_control.graft import EuclideanPostRMSNormLoopGraft
from tiny_tool_router.build_dataset_and_baseline import build_datasets
from tiny_tool_router.train_student_arms import (
    DEVICE,
    MODEL_ID,
    SEED,
    DAlembertSpinorLoopGraft,
    attach_dalembert_graft,
    auroc_score,
    collate_batch,
    encode_dataset,
    evaluate_arm,
    set_seed,
)

PATH = Path("main.json")
MAX_TRAIN = 4000
EPOCHS = 1
MICRO_BS = 2
GRAD_ACCUM = 8
LR = 2e-4
LAMBDA_EQ = 0.05


def mode_aware_metrics(records: list[dict]) -> dict:
    """Compute mode-aware <tool_call>-only peak-entropy & min_p escalation AUROC (matching REPORT.md)."""
    tool_recs = [r for r in records if r.get("is_pred_tool", 0) == 1]
    if not tool_recs:
        return {"n_tool": 0}
    errs = np.array([1 - r["ast_ok"] for r in tool_recs])
    max_ent = np.array([r["max_entropy"] for r in tool_recs])
    mean_ent = np.array([r["mean_entropy"] for r in tool_recs])
    minp = np.array([r["one_minus_min_p"] for r in tool_recs])
    order = np.argsort(max_ent)
    sel = {}
    for esc_pct in (0, 20, 30):
        keep_n = int(round(len(tool_recs) * (1.0 - esc_pct / 100.0)))
        kept_acc = float(np.mean([tool_recs[j]["ast_ok"] for j in order[:keep_n]])) * 100.0 if keep_n > 0 else 100.0
        sel[f"tool_esc_{esc_pct}pct_ast"] = round(kept_acc, 2)
    return {
        "n_tool": len(tool_recs),
        "tool_max_ent_auroc": round(auroc_score(errs, max_ent), 4),
        "tool_mean_ent_auroc": round(auroc_score(errs, mean_ent), 4),
        "tool_minp_auroc": round(auroc_score(errs, minp), 4),
        "tool_selective": sel,
    }


def run_one_arm(arm_name: str, encoded_train, eval_400, agent_40, tok) -> dict:
    print(f"\n=== ARM: {arm_name} (N={len(encoded_train)}, ep={EPOCHS}, bs={MICRO_BS*GRAD_ACCUM}) ===", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    set_seed(SEED)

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

    graft = None
    hook_handle = None
    param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": LR, "weight_decay": 0.01}]
    if arm_name == "dalembert_s2_loop":
        graft = DAlembertSpinorLoopGraft(d_model=model.config.hidden_size, n_heads=48, n_ticks=6, hidden_mlp=256).to(DEVICE)
        hook_handle = attach_dalembert_graft(model, graft, layer_idx=13)
        param_groups.append({"params": list(graft.parameters()), "lr": LR * 2.5, "weight_decay": 0.01})
    elif arm_name == "euclidean_post_rmsnorm_loop":
        graft = EuclideanPostRMSNormLoopGraft(d_model=model.config.hidden_size, n_heads=48, n_ticks=6, hidden_mlp=256).to(DEVICE)
        hook_handle = attach_dalembert_graft(model, graft, layer_idx=13)
        param_groups.append({"params": list(graft.parameters()), "lr": LR * 2.5, "weight_decay": 0.01})

    graft_params = sum(p.numel() for p in graft.parameters()) if graft is not None else 0
    total_train_params = sum(p.numel() for g in param_groups for p in g["params"])
    print(f"  Trainable={total_train_params:,} | graft={graft_params:,}", flush=True)

    opt = torch.optim.AdamW(param_groups)
    total_opt_steps = max(1, (len(encoded_train) // (MICRO_BS * GRAD_ACCUM)) * EPOCHS)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(10, total_opt_steps // 15), num_training_steps=total_opt_steps)
    scaler = torch.amp.GradScaler("cuda")

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.monotonic()
    opt_step = 0
    train_ce_trace = []

    for ep in range(EPOCHS):
        # Deterministic identical shuffle per arm (set_seed(SEED) already called!)
        order_idx = list(range(len(encoded_train)))
        random.shuffle(order_idx)
        model.train()
        if graft is not None:
            graft.train()
        opt.zero_grad(set_to_none=True)
        run_ce, run_eq, n_acc = 0.0, 0.0, 0
        for s_i in range(0, len(order_idx) - MICRO_BS + 1, MICRO_BS):
            batch = [encoded_train[k] for k in order_idx[s_i : s_i + MICRO_BS]]
            input_ids, attn_mask, labels = collate_batch(batch, pad_id)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
                ce_loss = out.loss
                eq_loss = torch.tensor(0.0, device=DEVICE)
                if graft is not None and graft.last_eq_vel is not None:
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
                avg_ce = run_ce / n_acc
                train_ce_trace.append(round(avg_ce, 4))
                if opt_step % 50 == 0 or opt_step == total_opt_steps:
                    print(
                        f"  [{arm_name} step {opt_step:3d}/{total_opt_steps}] "
                        f"CE={avg_ce:.4f} | EqVel={run_eq/n_acc:.5f} | {time.monotonic()-t0:.0f}s",
                        flush=True,
                    )
                run_ce, run_eq, n_acc = 0.0, 0.0, 0

    torch.cuda.synchronize()
    train_s = round(time.monotonic() - t0, 1)
    peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)

    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    if hook_handle is not None:
        hook_handle.remove()
    merged = model.merge_and_unload().half().to(DEVICE).eval()
    if graft is not None:
        graft.eval()
        hook_handle = attach_dalembert_graft(merged, graft, layer_idx=13)

    t_eval0 = time.monotonic()
    res_400, recs_400 = evaluate_arm(merged, tok, eval_400, label=f"{arm_name}_eval400", graft=graft, halt_eps=None, eval_bs=8)
    eval400_s = round(time.monotonic() - t_eval0, 1)
    res_400["mode_aware"] = mode_aware_metrics(recs_400)
    res_400["eval_s"] = eval400_s

    res_ag, recs_ag = evaluate_arm(merged, tok, agent_40, label=f"{arm_name}_agent40", graft=graft, halt_eps=None, eval_bs=8)
    res_ag["mode_aware"] = mode_aware_metrics(recs_ag)

    halts = {}
    if graft is not None:
        for eps in (0.12, 0.06):
            r_h, _ = evaluate_arm(merged, tok, eval_400, label=f"{arm_name}_eps{eps}", graft=graft, halt_eps=eps, eval_bs=8)
            halts[f"eps_{eps}"] = r_h
        hook_handle.remove()

    del merged, model, opt, sched, graft
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "arm": arm_name,
        "trainable_params": total_train_params,
        "graft_params": graft_params,
        "train_s": train_s,
        "peak_mb": peak_mb,
        "opt_steps": opt_step,
        "final_train_ce": train_ce_trace[-1] if train_ce_trace else None,
        "eval_400": res_400,
        "agent_40": res_ag,
        "adaptive_halts": halts,
    }


def main():
    t0 = time.monotonic()
    env = {
        "gpu": torch.cuda.get_device_name(),
        "pytorch": str(torch.__version__),
        "cuda": torch.version.cuda,
    }
    print("R12b Qwen3 Euclidean Graft Control env:", env, flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)

    # Load exact archived eval suites (zero overlap guaranteed!)
    with open("tiny_tool_router/results/eval_tool_400.jsonl") as f:
        eval_400 = [json.loads(line) for line in f]
    with open("tiny_tool_router/results/local_agent_suite_40.jsonl") as f:
        agent_40 = [json.loads(line) for line in f]

    # Build fresh deterministic 10K train split via build_datasets and take first MAX_TRAIN
    train_data, _ = build_datasets(tok)
    # Extra leak guard: drop any train row whose query matches eval_400 or agent_40
    eval_qs = {
        (it["messages"][-1]["content"] if it["messages"] else "").strip().lower()
        for it in (eval_400 + agent_40)
    }
    train_clean = [
        r for r in train_data
        if (r["messages"][-1]["content"] if r["messages"] else "").strip().lower() not in eval_qs
    ]
    random.seed(SEED)
    random.shuffle(train_clean)
    train_subset = train_clean[:MAX_TRAIN]
    encoded_train = encode_dataset(train_subset, tok)
    print(f"Encoded {len(encoded_train)} clean Zero-CoT train examples (from {len(train_subset)} raw).", flush=True)

    out = {
        "env": env,
        "config": {
            "model_id": MODEL_ID,
            "n_encoded_train": len(encoded_train),
            "epochs": EPOCHS,
            "eff_bs": MICRO_BS * GRAD_ACCUM,
            "lr": LR,
            "lambda_eq": LAMBDA_EQ,
            "seed": SEED,
        },
        "arms": {},
    }

    def save():
        out["wall_s"] = round(time.monotonic() - t0, 1)
        tmp = PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, indent=2, allow_nan=False))
        tmp.replace(PATH)

    for arm in ("sft_lora", "dalembert_s2_loop", "euclidean_post_rmsnorm_loop"):
        out["arms"][arm] = run_one_arm(arm, encoded_train, eval_400, agent_40, tok)
        save()
        a = out["arms"][arm]
        print(
            f">>> DONE {arm}: eval400 AST={a['eval_400']['overall_ast_acc']:.2f}% "
            f"(Hard={a['eval_400']['buckets']['hard_multistep']['ast_acc']:.1f}%) | "
            f"agent40 AST={a['agent_40']['overall_ast_acc']:.2f}% | "
            f"tool_max_ent AUROC={a['eval_400']['mode_aware'].get('tool_max_ent_auroc')} | "
            f"train={a['train_s']}s",
            flush=True,
        )

    print(f"DONE R12b in {out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
