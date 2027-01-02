"""
Step 3 (Colab T4): 4-Bit NF4 QLoRA Fine-Tuning of `google/gemma-4-E2B-it` (Zero-CoT Tool Agent)
with `audio_tower` and `vision_tower` 100% FROZEN so direct voice-in stays completely intact!

Targets ONLY `language_model` projections (`q/k/v/o/gate/up/down_proj`), trains strictly on
assistant target tokens ending with `<turn|>`, saves the compact LoRA adapter (`gemma4_tool_lora/`),
and evaluates on:
  - `exa_ios_mcp_40.jsonl` (Exa Search + iOS EventKit/Reminders/Notes/Contacts/Shortcuts/Abstain)
  - `local_agent_suite_40.jsonl` (OOD local dev CLI/git tasks)
  - `eval_tool_400.jsonl` (0% tool-set overlap general benchmark)
"""

import argparse
import json
import os
import random
import time

import numpy as np
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoProcessor, BitsAndBytesConfig, get_cosine_schedule_with_warmup

try:
    from transformers import Gemma4ForConditionalGeneration as Gemma4ModelCls
except ImportError:
    from transformers import AutoModelForCausalLM as Gemma4ModelCls

from gemma4_utils import prepare_gemma4_messages
from step1_gemma4_baseline import evaluate_gemma4

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_ID = "google/gemma-4-E2B-it"
SEED = 42


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def encode_gemma4_train(rows, tok, max_len=1280):
    eot_id = tok.convert_tokens_to_ids("<turn|>")
    stop_id = eot_id if (isinstance(eot_id, int) and eot_id >= 0) else tok.eos_token_id
    encoded = []
    for r in rows:
        msgs = prepare_gemma4_messages(r["messages"])
        prompt = tok.apply_chat_template(
            msgs, tools=r["tools"], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        p_ids = tok.encode(prompt, add_special_tokens=False)
        t_ids = tok.encode(r["target_text"], add_special_tokens=False) + [stop_id]
        if len(p_ids) + len(t_ids) > max_len or len(t_ids) < 2:
            continue
        ids = p_ids + t_ids
        labels = [-100] * len(p_ids) + t_ids
        encoded.append((ids, labels))
    return encoded


def collate_batch(batch, pad_id):
    max_l = ((max(len(x[0]) for x in batch) + 7) // 8) * 8
    input_ids = torch.full((len(batch), max_l), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((len(batch), max_l), dtype=torch.long)
    labels = torch.full((len(batch), max_l), -100, dtype=torch.long)
    for i, (ids, lbs) in enumerate(batch):
        L = len(ids)
        input_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
        attn_mask[i, :L] = 1
        labels[i, :L] = torch.tensor(lbs, dtype=torch.long)
    return input_ids.to(DEVICE), attn_mask.to(DEVICE), labels.to(DEVICE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-train", type=int, default=4800)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    args, _ = ap.parse_known_args()

    set_seed(SEED)
    proc = AutoProcessor.from_pretrained(MODEL_ID)
    tok = proc.tokenizer

    with open("gemma4_train.jsonl") as f:
        train_rows = [json.loads(l) for l in f]
    # Keep ALL exa_ios_mcp examples + balanced sample of general corpus up to max_train
    exa_rows = [r for r in train_rows if r.get("source") == "exa_ios_mcp"]
    gen_rows = [r for r in train_rows if r.get("source") != "exa_ios_mcp"]
    random.shuffle(gen_rows)
    selected = exa_rows + gen_rows[:max(0, args.max_train - len(exa_rows))]
    random.shuffle(selected)

    encoded = encode_gemma4_train(selected, tok)
    print(f"Encoded {len(encoded)} Gemma 4 Zero-CoT train examples (incl. {len(exa_rows)} Exa+iOS MCP rows)")

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = Gemma4ModelCls.from_pretrained(MODEL_ID, quantization_config=bnb, device_map="auto")
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad = False
    # Do NOT call prepare_model_for_kbit_training (it casts 2.35B PLE embeddings to fp32 -> 8.75 GB OOM!)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    # LoRA STRICTLY on language_model layers — audio_tower & vision_tower stay 100% frozen!
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    print(f"After LoRA attach, GPU VRAM allocated: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    # Verify zero audio/vision parameters are trainable!
    trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
    bad = [n for n in trainable_names if any(k in n for k in ("audio", "vision", "multi_modal"))]
    assert not bad, f"Unexpected non-LM trainable params: {bad[:5]}"
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable LoRA params: {n_train/1e6:.2f}M across {len(trainable_names)} LM tensors (0 audio/vision params touched!)")

    # CRITICAL: micro_bs=1, grad_accum=16 -> ZERO padding tokens (Gemma 4 sliding-window/PLE safety!)
    micro_bs, grad_accum = 1, 16
    eff_bs = micro_bs * grad_accum
    total_steps = max(1, (len(encoded) // eff_bs) * args.epochs)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(10, total_steps // 15), num_training_steps=total_steps)
    scaler = torch.amp.GradScaler("cuda")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    t0 = time.time()
    opt_step = 0
    for ep in range(args.epochs):
        random.shuffle(encoded)
        model.train()
        opt.zero_grad(set_to_none=True)
        run_ce, n_acc = 0.0, 0
        for ids, lbs in encoded:
            input_ids = torch.tensor([ids], dtype=torch.long, device=DEVICE)
            attn_mask = torch.ones_like(input_ids)
            labels = torch.tensor([lbs], dtype=torch.long, device=DEVICE)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
                loss = out.loss / grad_accum
            scaler.scale(loss).backward()
            run_ce += float(out.loss.item())
            n_acc += 1
            if n_acc == grad_accum:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step % 25 == 0 or opt_step == total_steps:
                    print(f"  [ep {ep+1}/{args.epochs} | step {opt_step:4d}/{total_steps}] CE={run_ce/n_acc:.4f} | lr={sched.get_last_lr()[0]:.2e} | {time.time()-t0:.0f}s")
                run_ce, n_acc = 0.0, 0

    train_s = round(time.time() - t0, 1)
    out_adapter = "gemma4_tool_lora"
    model.save_pretrained(out_adapter)
    tok.save_pretrained(out_adapter)
    print(f"Saved frozen-audio LoRA adapter to {out_adapter}/ ({train_s:.0f}s)")

    # Quick bs=1 (zero-padding) verification on exa_ios_mcp_40 right on T4; full eval runs 15x faster locally on MLX Metal!
    model.config.use_cache = True
    model.eval()
    with open("exa_ios_mcp_40.jsonl") as f:
        exa_40 = [json.loads(l) for l in f]
    r_exa, _ = evaluate_gemma4(model, tok, exa_40, "ft_gemma4_exa_ios40_bs1", eval_bs=1)
    summary = {"train_s": train_s, "exa_ios_40_t4_bs1": r_exa}
    with open("gemma4_ft_t4_check.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== T4 QUICK CHECK (EXA+IOS 40, BS=1) ===")
    print(json.dumps(summary, indent=2))
    print("DONE STEP 3 GEMMA4 QLORA TRAIN")


if __name__ == "__main__":
    main()
