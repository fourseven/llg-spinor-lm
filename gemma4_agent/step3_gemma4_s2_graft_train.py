"""
Arm 2 (Colab T4): Controlled A/B of Frozen-Audio `google/gemma-4-E2B-it` QLoRA +
Mid-Layer Mars-v4 Cayley-Mobius S^2 D'Alembert Looped Graft (attached after global layer 19).

Improvements over overnight Qwen3-0.6B Arm 2:
  1. Placed right after Gemma 4's middle global `full_attention` layer (layer 19 of 35)
     so the S^2 spinor ODE sees full global context over <tools>, <|audio|>, and <|tool_response>.
  2. Learnable ReZero gate `alpha` (init 0.0) * normal-init `out_proj` -> bit-identical to
     stock Gemma 4 at step 0 while unblocking inner S^2 ODE gradients by step 2!
  3. Exact Mars-v4 Cayley-Mobius S^2 integrator (H=64 spinors, 192D) + 7-param Uniaxial+DM
     chiral head-to-head attention + K=6 weight-tied ticks + D'Alembert velocity loss (lambda=0.03).
  4. Saves both `gemma4_s2_lora/` AND `gemma4_s2_graft.pt` (+ `.npz` for direct MLX loading on Apple Silicon!).
"""

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, BitsAndBytesConfig, get_cosine_schedule_with_warmup

try:
    from transformers import Gemma4ForConditionalGeneration as Gemma4ModelCls
except ImportError:
    from transformers import AutoModelForCausalLM as Gemma4ModelCls

from gemma4_utils import prepare_gemma4_messages, score_gemma4_prediction
from step2_gemma4_qlora_train import encode_gemma4_train, set_seed

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_ID = "google/gemma-4-E2B-it"
SEED = 42


def cayley_mobius_llg_step(s: torch.Tensor, B: torch.Tensor, omega_raw: torch.Tensor, gamma_raw: torch.Tensor):
    """Exact S^2-preserving Cayley SO(3) precession + Mobius hyperbolic Gilbert damping."""
    c_w = 0.5 * F.softplus(omega_raw).view(*([1] * (s.ndim - 2)), -1, 1)
    gam = 0.8 * torch.sigmoid(gamma_raw).view(*([1] * (s.ndim - 2)), -1, 1)

    b_norm2 = (B * B).sum(dim=-1, keepdim=True)
    u_max2 = 1.25 * 1.25
    r = (c_w / torch.sqrt(1.0 + (c_w * c_w) * b_norm2 / u_max2)) * B
    r2 = (r * r).sum(dim=-1, keepdim=True)
    r_x_s = torch.cross(r, s, dim=-1)
    r_x_r_x_s = torch.cross(r, r_x_s, dim=-1)
    s_rot = s + (2.0 / (1.0 + r2)) * (r_x_s + r_x_r_x_s)

    p = (0.5 * gam / torch.sqrt(1.0 + b_norm2)) * B
    p2 = (p * p).sum(dim=-1, keepdim=True)
    p0 = 1.0 + 0.25 * p2
    p_dot_s = (p * s_rot).sum(dim=-1, keepdim=True)
    num = (p0 * p0 - p2) * s_rot + 2.0 * (p_dot_s + p0) * p
    den = (p0 * p0 + p2) + 2.0 * p0 * p_dot_s
    return num / den.clamp_min(1e-6)


class Gemma4SpinorLoopGraft(nn.Module):
    """Zero-gated mid-layer Mars-v4 S^2 Cayley-Mobius + DM Chiral D'Alembert Thinking Graft."""

    def __init__(self, d_model: int = 1536, n_heads: int = 64, n_ticks: int = 6, hidden_mlp: int = 256):
        super().__init__()
        self.d_model = d_model
        self.H = n_heads
        self.D_s = n_heads * 3
        self.n_ticks = n_ticks

        self.in_norm = nn.RMSNorm(d_model)
        self.to_s0 = nn.Linear(d_model, self.D_s, bias=False)
        self.to_cond = nn.Linear(d_model, self.D_s, bias=False)

        # Mars v4 Uniaxial + Dzyaloshinskii-Moriya chiral attention across H spinors
        self.dm_a = nn.Parameter(torch.ones(1))
        self.dm_b = nn.Parameter(torch.zeros(1))
        self.dm_n = nn.Parameter(torch.tensor([0.0, 0.0, 1.0]))
        self.dm_w = nn.Parameter(torch.randn(3) * 0.1)
        self.slot_bias = nn.Parameter(torch.zeros(n_heads, n_heads))
        self.attn_scale = nn.Parameter(torch.tensor(1.5))

        # Conditioned axial reaction MLP
        self.rx_in = nn.Linear(self.D_s * 2, hidden_mlp)
        self.rx_out = nn.Linear(hidden_mlp, self.D_s)

        # Per-head LLG precession & Gilbert damping
        self.omega_a = nn.Parameter(torch.full((n_heads,), -0.5))
        self.gamma_a = nn.Parameter(torch.full((n_heads,), 0.0))
        self.omega_m = nn.Parameter(torch.full((n_heads,), -0.5))
        self.gamma_m = nn.Parameter(torch.full((n_heads,), 0.2))

        # ReZero gate (exact 0 at init -> identity at step 0, fast gradient flow by step 2!)
        self.out_proj = nn.Linear(self.D_s, d_model, bias=False)
        nn.init.normal_(self.out_proj.weight, std=0.02)
        self.gate_alpha = nn.Parameter(torch.tensor(0.0))

        self.last_eq_vel = None
        self.halt_eps = None
        self.last_halt_steps = []

    def _one_tick(self, s: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        N, H, _ = s.shape
        n_unit = F.normalize(self.dm_n.float(), dim=-1)
        w = self.dm_w.float().view(1, 1, 3)
        ms = (
            self.dm_a.float() * s
            + self.dm_b.float() * (s * n_unit.view(1, 1, 3)).sum(-1, keepdim=True) * n_unit.view(1, 1, 3)
            + torch.cross(w.expand_as(s), s, dim=-1)
        )
        logits = self.attn_scale.float() * torch.bmm(s, ms.transpose(1, 2)) + self.slot_bias.float().unsqueeze(0)
        attn_w = F.softmax(logits, dim=-1)
        B_attn = torch.bmm(attn_w, s)
        s_mid = cayley_mobius_llg_step(s, B_attn, self.omega_a.float(), self.gamma_a.float())

        rx_inp = torch.cat([s_mid.reshape(N, self.D_s), cond], dim=-1)
        B_rx = self.rx_out(F.silu(self.rx_in(rx_inp.to(self.rx_in.weight.dtype)))).float().view(N, H, 3)
        return cayley_mobius_llg_step(s_mid, B_rx, self.omega_m.float(), self.gamma_m.float())

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        B, T, D = h.shape
        h_n = self.in_norm(h.to(self.to_s0.weight.dtype))
        s0 = F.normalize(self.to_s0(h_n).float().view(B * T, self.H, 3), dim=-1)
        cond = self.to_cond(h_n).float().view(B * T, self.D_s)

        s = s0
        if self.halt_eps is None or self.training:
            prev_s = s
            for _ in range(self.n_ticks):
                prev_s = s
                s = self._one_tick(s, cond)
            self.last_eq_vel = (s - prev_s).pow(2).sum(dim=-1).sqrt().mean(dim=-1).view(B, T)
        else:
            active = torch.ones(B * T, dtype=torch.bool, device=h.device)
            steps_taken = torch.zeros(B * T, dtype=torch.float32, device=h.device)
            for k in range(1, self.n_ticks + 1):
                if not active.any():
                    break
                s_new = self._one_tick(s, cond)
                step_v = (s_new - s).pow(2).sum(dim=-1).sqrt().mean(dim=-1)
                s = torch.where(active.view(-1, 1, 1), s_new, s)
                steps_taken = torch.where(active, torch.full_like(steps_taken, float(k)), steps_taken)
                active = active & (step_v >= self.halt_eps)
            self.last_halt_steps.append(float(steps_taken.view(B, T)[:, -1].mean().item()))
            self.last_eq_vel = None

        delta = (s - s0).reshape(B, T, self.D_s).to(self.out_proj.weight.dtype)
        return h + (self.gate_alpha.to(h.dtype) * self.out_proj(delta).to(h.dtype))


def get_gemma4_lm_layers(model):
    # Handle PeftModel(Gemma4ForConditionalGeneration) OR raw Gemma4ForConditionalGeneration
    m = model
    if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
        m = m.base_model.model
    if hasattr(m, "model") and hasattr(m.model, "language_model"):
        return m.model.language_model.layers
    if hasattr(m, "language_model"):
        return m.language_model.layers
    raise AttributeError(f"Could not locate Gemma4 language_model layers on {type(model)}")


def attach_gemma4_s2_graft(model, graft: Gemma4SpinorLoopGraft, layer_idx: int = 19):
    layers = get_gemma4_lm_layers(model)

    def hook(_mod, _inp, out):
        if isinstance(out, tuple):
            return (graft(out[0]),) + out[1:]
        return graft(out)

    return layers[layer_idx].register_forward_hook(hook)


@torch.no_grad()
def eval_bs1_with_graft(model, tok, eval_data, label, graft: Gemma4SpinorLoopGraft, halt_eps=None):
    model.eval()
    graft.eval()
    graft.halt_eps = halt_eps
    eos_ids = [tok.eos_token_id]
    for stop_tok in ("<turn|>", "<|tool_response>"):
        sid = tok.convert_tokens_to_ids(stop_tok)
        if isinstance(sid, int) and sid >= 0 and sid not in eos_ids:
            eos_ids.append(sid)

    recs = []
    t0 = time.time()
    for it in eval_data:
        graft.last_halt_steps = []
        prompt = tok.apply_chat_template(
            prepare_gemma4_messages(it["messages"]),
            tools=it["tools"], tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        inp = tok(prompt, return_tensors="pt", add_special_tokens=False).to(DEVICE)
        out = model.generate(**inp, max_new_tokens=150, do_sample=False, eos_token_id=eos_ids)
        txt = tok.decode(out[0, inp.input_ids.shape[1]:], skip_special_tokens=False).strip()
        sc = score_gemma4_prediction(txt, it)
        steps = float(np.mean(graft.last_halt_steps)) if graft.last_halt_steps else float(graft.n_ticks)
        recs.append({"bucket": it["bucket"], "ast_ok": int(sc["ast_ok"]), "name_ok": int(sc["name_ok"]), "steps": steps})

    graft.halt_eps = None
    res = {"label": label, "halt_eps": halt_eps, "n": len(recs), "buckets": {}}
    for b in ("easy", "medium", "hard_multistep", "abstain"):
        sub = [r for r in recs if r["bucket"] == b]
        if sub:
            res["buckets"][b] = {
                "ast_acc": round(float(np.mean([r["ast_ok"] for r in sub]) * 100), 2),
                "name_acc": round(float(np.mean([r["name_ok"] for r in sub]) * 100), 2),
                "avg_steps": round(float(np.mean([r["steps"] for r in sub])), 2),
            }
    res["overall_ast_acc"] = round(float(np.mean([r["ast_ok"] for r in recs]) * 100), 2)
    res["overall_name_acc"] = round(float(np.mean([r["name_ok"] for r in recs]) * 100), 2)
    res["avg_steps"] = round(float(np.mean([r["steps"] for r in recs])), 2)
    res["eval_s"] = round(time.time() - t0, 1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-train", type=int, default=4800)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--lambda-eq", type=float, default=0.03)
    args, _ = ap.parse_known_args()

    set_seed(SEED)
    proc = AutoProcessor.from_pretrained(MODEL_ID)
    tok = proc.tokenizer

    with open("gemma4_train.jsonl") as f:
        train_rows = [json.loads(l) for l in f]
    exa_rows = [r for r in train_rows if r.get("source") == "exa_ios_mcp"]
    gen_rows = [r for r in train_rows if r.get("source") != "exa_ios_mcp"]
    random.shuffle(gen_rows)
    selected = exa_rows + gen_rows[:max(0, args.max_train - len(exa_rows))]
    random.shuffle(selected)

    encoded = encode_gemma4_train(selected, tok)
    print(f"[S2 GRAFT] Encoded {len(encoded)} Gemma 4 Zero-CoT train examples (identical split to Arm 1)")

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
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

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

    d_model = model.config.text_config.hidden_size
    graft = Gemma4SpinorLoopGraft(d_model=d_model, n_heads=64, n_ticks=6, hidden_mlp=256).to(DEVICE)
    hook_handle = attach_gemma4_s2_graft(model, graft, layer_idx=19)

    lora_params = [p for p in model.parameters() if p.requires_grad]
    graft_params = list(graft.parameters())
    print(f"LoRA params: {sum(p.numel() for p in lora_params)/1e6:.2f}M | S^2 Graft params: {sum(p.numel() for p in graft_params)/1e6:.2f}M (after global layer 19, 0 audio/vision params touched!)")

    micro_bs, grad_accum = 1, 16
    total_steps = max(1, (len(encoded) // grad_accum) * args.epochs)
    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": args.lr, "weight_decay": 0.01},
        {"params": graft_params, "lr": args.lr * 4.0, "weight_decay": 0.01},
    ])
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(10, total_steps // 15), num_training_steps=total_steps)
    scaler = torch.amp.GradScaler("cuda")

    t0 = time.time()
    opt_step = 0
    for ep in range(args.epochs):
        random.shuffle(encoded)
        model.train()
        graft.train()
        opt.zero_grad(set_to_none=True)
        run_ce, run_eq, n_acc = 0.0, 0.0, 0
        for ids, lbs in encoded:
            input_ids = torch.tensor([ids], dtype=torch.long, device=DEVICE)
            attn_mask = torch.ones_like(input_ids)
            labels = torch.tensor([lbs], dtype=torch.long, device=DEVICE)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
                ce_loss = out.loss
                eq_loss = torch.tensor(0.0, device=DEVICE)
                if graft.last_eq_vel is not None:
                    tgt_mask = (labels != -100).float()
                    if tgt_mask.sum() > 0:
                        eq_loss = (graft.last_eq_vel.pow(2) * tgt_mask).sum() / tgt_mask.sum()
                loss = (ce_loss + args.lambda_eq * eq_loss) / grad_accum
            scaler.scale(loss).backward()
            run_ce += float(ce_loss.item())
            run_eq += float(eq_loss.item())
            n_acc += 1
            if n_acc == grad_accum:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(lora_params + graft_params, 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step % 25 == 0 or opt_step == total_steps:
                    print(
                        f"  [S2 ep {ep+1}/{args.epochs} | step {opt_step:4d}/{total_steps}] "
                        f"CE={run_ce/n_acc:.4f} | EqVel={run_eq/n_acc:.5f} | alpha={graft.gate_alpha.item():.4f} | {time.time()-t0:.0f}s"
                    )
                run_ce, run_eq, n_acc = 0.0, 0.0, 0

    train_s = round(time.time() - t0, 1)
    out_dir = "gemma4_s2_lora"
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    torch.save(graft.state_dict(), os.path.join(out_dir, "gemma4_s2_graft.pt"))
    # Also save pure numpy .npz so Apple Silicon MLX loads the S^2 graft directly with zero PyTorch dependency!
    np.savez(
        os.path.join(out_dir, "gemma4_s2_graft.npz"),
        **{k: v.detach().cpu().float().numpy() for k, v in graft.state_dict().items()},
    )
    print(f"Saved S^2-grafted LoRA + graft (.pt & .npz) to {out_dir}/ ({train_s:.0f}s, final alpha={graft.gate_alpha.item():.4f})")

    model.config.use_cache = True
    with open("exa_ios_mcp_40.jsonl") as f:
        exa_40 = [json.loads(l) for l in f]
    r_full = eval_bs1_with_graft(model, tok, exa_40, "gemma4_s2_exa40_full", graft, halt_eps=None)
    r_h08 = eval_bs1_with_graft(model, tok, exa_40, "gemma4_s2_exa40_eps0.08", graft, halt_eps=0.08)
    r_h04 = eval_bs1_with_graft(model, tok, exa_40, "gemma4_s2_exa40_eps0.04", graft, halt_eps=0.04)
    hook_handle.remove()

    summary = {
        "train_s": train_s,
        "final_gate_alpha": round(float(graft.gate_alpha.item()), 5),
        "exa_ios_40_full": r_full,
        "exa_ios_40_eps0.08": r_h08,
        "exa_ios_40_eps0.04": r_h04,
    }
    with open("gemma4_s2_t4_check.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\n=== GEMMA 4 + S^2 GRAFT QUICK CHECK (EXA+IOS 40, BS=1) ===")
    print(json.dumps(summary, indent=2))
    print("DONE ARM 2 GEMMA4 S^2 GRAFT TRAIN")


if __name__ == "__main__":
    main()
