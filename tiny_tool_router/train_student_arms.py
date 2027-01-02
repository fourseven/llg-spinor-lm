"""
Step 3: Controlled Training of Zero-CoT Tool-Router Student Arms on Qwen/Qwen3-0.6B:
  - Arm 1 (`sft_lora`): Standard LoRA (r=16, alpha=32) on all linear projections.
  - Arm 2 (`dalembert_s2_loop`): Identical LoRA + Zero-Init Mid-Layer D'Alembert Cayley-Mobius
    S^2 Looped Thinking Graft (64 S^2 spinor heads, 7-param Uniaxial+DM chiral head-attention,
    exact Cayley-Mobius LLG step, K=6 ticks, trained with D'Alembert velocity loss lambda_eq).

Features:
  - 100% Zero-CoT (enable_thinking=False), loss strictly on assistant target tokens (-100 masked prompt)
  - Supports mixing in local Neutrino-2 hard distilled traces (`neutrino_hard_train.jsonl`) if present!
  - Evaluates Easy / Medium / Hard Multi-Step / Abstain AST Acc + D'Alembert Adaptive Halting Steps
    (zero difficulty labels!) + free `mean_entropy` Escalation AUROC & Selective Accuracy.
  - Saves merged FP16 HuggingFace weights + standalone D'Alembert graft weights for Step 4 & 5.
"""

import argparse
import copy
import json
import math
import os
import random
import re
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_ID = "Qwen/Qwen3-0.6B"
SEED = 42

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", flags=re.S)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ===========================================================================
# 1. Exact Cayley-Mobius S^2 LLG Integrator + Chiral DM Head Attention
#    (Mars v4 S^2 geometry + Tier 1.1 D'Alembert Equilibrium Halting)
# ===========================================================================

def cayley_mobius_llg_step(s: torch.Tensor, B: torch.Tensor, omega_raw: torch.Tensor, gamma_raw: torch.Tensor):
    """Exact S^2-preserving Cayley SO(3) precession + Mobius hyperbolic Gilbert damping.
    s, B: [..., H, 3] (float32 for unitarity)
    omega_raw, gamma_raw: [H]
    Returns s_next: [..., H, 3] with ||s_next||_2 == 1 identically (zero sin/cos/exp).
    """
    c_w = 0.5 * F.softplus(omega_raw).view(*([1] * (s.ndim - 2)), -1, 1)
    gam = 0.8 * torch.sigmoid(gamma_raw).view(*([1] * (s.ndim - 2)), -1, 1)

    b_norm2 = (B * B).sum(dim=-1, keepdim=True)
    # 1. Bounded Cayley SO(3) precession (u_max = 1.25)
    u_max2 = 1.25 * 1.25
    r = (c_w / torch.sqrt(1.0 + (c_w * c_w) * b_norm2 / u_max2)) * B
    r2 = (r * r).sum(dim=-1, keepdim=True)
    r_x_s = torch.cross(r, s, dim=-1)
    r_x_r_x_s = torch.cross(r, r_x_s, dim=-1)
    s_rot = s + (2.0 / (1.0 + r2)) * (r_x_s + r_x_r_x_s)

    # 2. Exact Mobius (hyperbolic) Gilbert damping
    p = (0.5 * gam / torch.sqrt(1.0 + b_norm2)) * B
    p2 = (p * p).sum(dim=-1, keepdim=True)
    p0 = 1.0 + 0.25 * p2
    p_dot_s = (p * s_rot).sum(dim=-1, keepdim=True)
    num = (p0 * p0 - p2) * s_rot + 2.0 * (p_dot_s + p0) * p
    den = (p0 * p0 + p2) + 2.0 * p0 * p_dot_s
    s_next = num / den.clamp_min(1e-6)
    return s_next


class DAlembertSpinorLoopGraft(nn.Module):
    """Zero-initialized mid-layer S^2 Spinor Looped Thinking Graft.
    Operates token-wise across H=48 spinor slots (144D) with:
      - Mars v4 7-param Uniaxial + Dzyaloshinskii-Moriya chiral head-to-head attention
      - Context-conditioned axial reaction MLP
      - Exact Cayley-Mobius S^2 LLG step (K weight-tied ticks)
      - D'Alembert velocity tracking ||S_K - S_{K-1}||^2 for zero-supervision adaptive halting
    100% KV-cache compatible (zero extra KV cache!) and bit-identical to base at init.
    """
    def __init__(self, d_model: int = 1024, n_heads: int = 48, n_ticks: int = 6, hidden_mlp: int = 256):
        super().__init__()
        self.d_model = d_model
        self.H = n_heads
        self.D_s = n_heads * 3
        self.n_ticks = n_ticks

        self.in_norm = nn.RMSNorm(d_model)
        self.to_s0 = nn.Linear(d_model, self.D_s, bias=False)
        self.to_cond = nn.Linear(d_model, self.D_s, bias=False)

        # Mars v4 Uniaxial + DM chiral attention across the H spinor slots (7 params per channel group)
        # M_qk = a*I + b*(n n^T) + [w]_x
        self.dm_a = nn.Parameter(torch.ones(1))
        self.dm_b = nn.Parameter(torch.zeros(1))
        self.dm_n = nn.Parameter(torch.tensor([0.0, 0.0, 1.0]))
        self.dm_w = nn.Parameter(torch.randn(3) * 0.1)  # chiral antisymmetric Dzyaloshinskii-Moriya vector
        self.slot_bias = nn.Parameter(torch.zeros(n_heads, n_heads))
        self.attn_scale = nn.Parameter(torch.tensor(1.5))

        # Axial Reaction MLP: [s_mid (144), cond (144)] -> hidden_mlp -> 144 effective field B
        self.rx_in = nn.Linear(self.D_s * 2, hidden_mlp)
        self.rx_out = nn.Linear(hidden_mlp, self.D_s)

        # Per-head LLG precession & damping
        self.omega_a = nn.Parameter(torch.full((n_heads,), -0.5))
        self.gamma_a = nn.Parameter(torch.full((n_heads,), 0.0))
        self.omega_m = nn.Parameter(torch.full((n_heads,), -0.5))
        self.gamma_m = nn.Parameter(torch.full((n_heads,), 0.2))

        # Zero-init output projection -> exact identity at step 0!
        self.out_proj = nn.Linear(self.D_s, d_model, bias=False)
        nn.init.zeros_(self.out_proj.weight)

        # Runtime state for D'Alembert loss & adaptive halting telemetry
        self.last_eq_vel = None       # [B, T] final-tick speed ||S_K - S_{K-1}||
        self.halt_eps = None          # float threshold during inference (None = fixed n_ticks)
        self.last_halt_steps = []     # collected during eval

    def _one_tick(self, s: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # s: [N, H, 3] float32, cond: [N, D_s] float32
        N, H, _ = s.shape
        # 1. Chiral Uniaxial + DM spinor attention across H slots: z_ij = scale * (s_i^T M_qk s_j) + bias_ij
        n_unit = F.normalize(self.dm_n.float(), dim=-1)
        # M_qk @ s_j = a*s_j + b*(n^T s_j)*n + (w x s_j)
        w = self.dm_w.float().view(1, 1, 3)
        ms = self.dm_a.float() * s + self.dm_b.float() * (s * n_unit.view(1, 1, 3)).sum(-1, keepdim=True) * n_unit.view(1, 1, 3) + torch.cross(w.expand_as(s), s, dim=-1)
        logits = self.attn_scale.float() * torch.bmm(s, ms.transpose(1, 2)) + self.slot_bias.float().unsqueeze(0)
        attn_w = F.softmax(logits, dim=-1)
        B_attn = torch.bmm(attn_w, s)  # [N, H, 3]
        s_mid = cayley_mobius_llg_step(s, B_attn, self.omega_a.float(), self.gamma_a.float())

        # 2. Conditioned Axial Reaction -> S^2 LLG step
        rx_inp = torch.cat([s_mid.reshape(N, self.D_s), cond], dim=-1)
        B_rx = self.rx_out(F.silu(self.rx_in(rx_inp.to(self.rx_in.weight.dtype)))).float().view(N, H, 3)
        s_next = cayley_mobius_llg_step(s_mid, B_rx, self.omega_m.float(), self.gamma_m.float())
        return s_next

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
            # Final-tick mean L2 speed per token [B, T]
            vel = (s - prev_s).pow(2).sum(dim=-1).sqrt().mean(dim=-1).view(B, T)
            self.last_eq_vel = vel
        else:
            # Adaptive inference halting (per token!)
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
            self.last_halt_steps.append(steps_taken.view(B, T)[:, -1].detach().cpu().tolist())
            self.last_eq_vel = None

        delta = (s - s0).reshape(B, T, self.D_s).to(self.out_proj.weight.dtype)
        return h + self.out_proj(delta).to(h.dtype)


def attach_dalembert_graft(model, graft: DAlembertSpinorLoopGraft, layer_idx: int = 13):
    """Attach graft as a forward hook on transformer layer `layer_idx`."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        base_layers = model.model.layers
    else:
        base_layers = model.base_model.model.model.layers

    def hook(_mod, _inp, out):
        if isinstance(out, tuple):
            return (graft(out[0]),) + out[1:]
        return graft(out)

    return base_layers[layer_idx].register_forward_hook(hook)


# ===========================================================================
# 2. Tokenization (Strict Assistant-Only Loss Masking) & Evaluation
# ===========================================================================

def parse_tool_calls_from_text(text: str) -> list[dict]:
    calls = []
    for m in TOOL_CALL_RE.finditer(text):
        try:
            obj = json.loads(m.group(1).strip())
        except Exception:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("name"), str):
            args = obj.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    continue
            if isinstance(args, dict):
                calls.append({"name": obj["name"], "arguments": args})
    return calls


def norm_val(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return round(float(v), 4)
    if isinstance(v, str):
        return re.sub(r"\s+", " ", v.strip().lower())
    if isinstance(v, list):
        return [norm_val(x) for x in v]
    if isinstance(v, dict):
        return {str(k).strip().lower(): norm_val(val) for k, val in sorted(v.items())}
    return v


def canonical_call(c: dict) -> str:
    return json.dumps(
        {"name": c["name"].strip().lower(), "arguments": norm_val(c.get("arguments", {}))},
        sort_keys=True,
    )


def score_prediction(pred_text: str, item: dict) -> dict:
    pred_calls = parse_tool_calls_from_text(pred_text)
    if not item["expect_tool"]:
        ok = len(pred_calls) == 0
        return {"ast_ok": ok, "name_ok": ok, "json_ok": True}
    gold_calls = item["target_calls"]
    json_ok = (len(pred_calls) > 0) if "<tool_call>" in pred_text else False
    name_ok = sorted(c["name"].strip().lower() for c in pred_calls) == sorted(c["name"].strip().lower() for c in gold_calls)
    ast_ok = sorted(canonical_call(c) for c in pred_calls) == sorted(canonical_call(c) for c in gold_calls)
    return {"ast_ok": ast_ok, "name_ok": name_ok, "json_ok": json_ok}


def auroc_score(labels: np.ndarray, scores: np.ndarray) -> float:
    pos, neg = labels == 1, labels == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    s_sorted = scores[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def encode_dataset(rows, tok, max_len=1280):
    encoded = []
    eos_id = tok.eos_token_id
    for r in rows:
        prompt = tok.apply_chat_template(
            r["messages"], tools=r["tools"], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        p_ids = tok.encode(prompt, add_special_tokens=False)
        t_ids = tok.encode(r["target_text"], add_special_tokens=False) + [eos_id]
        if len(p_ids) + len(t_ids) > max_len or len(t_ids) < 2:
            continue
        ids = p_ids + t_ids
        labels = [-100] * len(p_ids) + t_ids
        encoded.append((ids, labels))
    return encoded


def collate_batch(batch, pad_id):
    max_l = max(len(x[0]) for x in batch)
    # Pad to multiple of 8 for Tensor Core efficiency
    max_l = ((max_l + 7) // 8) * 8
    input_ids = torch.full((len(batch), max_l), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((len(batch), max_l), dtype=torch.long)
    labels = torch.full((len(batch), max_l), -100, dtype=torch.long)
    for i, (ids, lbs) in enumerate(batch):
        L = len(ids)
        input_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
        attn_mask[i, :L] = 1
        labels[i, :L] = torch.tensor(lbs, dtype=torch.long)
    return input_ids.to(DEVICE), attn_mask.to(DEVICE), labels.to(DEVICE)


@torch.no_grad()
def evaluate_arm(model, tok, eval_data, label, graft=None, halt_eps=None, eval_bs=8):
    model.eval()
    if graft is not None:
        graft.eval()
        graft.halt_eps = halt_eps
    orig_padding_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    records = []
    t0 = time.time()
    for start in range(0, len(eval_data), eval_bs):
        chunk = eval_data[start:start + eval_bs]
        if graft is not None:
            graft.last_halt_steps = []
        prompts = [
            tok.apply_chat_template(
                it["messages"], tools=it["tools"], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            for it in chunk
        ]
        inp = tok(prompts, return_tensors="pt", padding=True).to(DEVICE)
        plen = inp.input_ids.shape[1]
        out = model.generate(
            **inp,
            max_new_tokens=144,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
            pad_token_id=tok.pad_token_id,
        )
        gen_seqs = out.sequences[:, plen:]  # [B, G]
        step_log_list = out.scores          # len G, each [B, V]
        halt_hist = graft.last_halt_steps if graft is not None else []

        for b_idx, item in enumerate(chunk):
            g_ids = gen_seqs[b_idx].tolist()
            ents, probs, per_tok_steps = [], [], []
            for t_i, tok_id in enumerate(g_ids):
                if tok_id == tok.eos_token_id or tok_id == tok.pad_token_id:
                    break
                logits_t = step_log_list[t_i][b_idx].float()
                p = F.softmax(logits_t, dim=-1)
                pt = float(p[tok_id].clamp_min(1e-9).item())
                ent = float(-(p * p.clamp_min(1e-9).log()).sum().item())
                ents.append(ent)
                probs.append(pt)
                if t_i < len(halt_hist):
                    per_tok_steps.append(halt_hist[t_i][b_idx])
            pred_text = tok.decode(g_ids[:len(ents)], skip_special_tokens=True).strip()
            sc = score_prediction(pred_text, item)
            mean_steps = float(np.mean(per_tok_steps)) if per_tok_steps else float(graft.n_ticks if graft else 0)
            records.append({
                "bucket": item["bucket"],
                "ast_ok": int(sc["ast_ok"]),
                "name_ok": int(sc["name_ok"]),
                "json_ok": int(sc["json_ok"]),
                "is_pred_tool": int("<tool_call>" in pred_text),
                "mean_entropy": float(np.mean(ents)) if ents else 0.0,
                "first_tok_entropy": float(ents[0]) if ents else 0.0,
                "max_entropy": float(np.max(ents)) if ents else 0.0,
                "one_minus_min_p": float(1.0 - min(probs)) if probs else 1.0,
                "n_toks": len(ents),
                "halt_steps": mean_steps,
            })
        if len(records) % 100 < eval_bs or len(records) == len(eval_data):
            acc = np.mean([r["ast_ok"] for r in records]) * 100
            print(f"  [{label}] {len(records)}/{len(eval_data)} ({time.time()-t0:.1f}s) | AST={acc:.1f}%")

    tok.padding_side = orig_padding_side
    if graft is not None:
        graft.halt_eps = None

    res = {"label": label, "halt_eps": halt_eps, "n": len(records), "buckets": {}}
    for b in ("easy", "medium", "hard_multistep", "abstain"):
        sub = [r for r in records if r["bucket"] == b]
        if not sub:
            continue
        res["buckets"][b] = {
            "n": len(sub),
            "ast_acc": round(float(np.mean([r["ast_ok"] for r in sub]) * 100), 2),
            "name_acc": round(float(np.mean([r["name_ok"] for r in sub]) * 100), 2),
            "json_ok": round(float(np.mean([r["json_ok"] for r in sub]) * 100), 2),
            "avg_halt_steps": round(float(np.mean([r["halt_steps"] for r in sub])), 2),
        }
    res["overall_ast_acc"] = round(float(np.mean([r["ast_ok"] for r in records]) * 100), 2)
    res["overall_name_acc"] = round(float(np.mean([r["name_ok"] for r in records]) * 100), 2)
    res["avg_toks"] = round(float(np.mean([r["n_toks"] for r in records])), 1)
    res["avg_halt_steps"] = round(float(np.mean([r["halt_steps"] for r in records])), 2)

    errs = np.array([1 - r["ast_ok"] for r in records])
    ent_s = np.array([r["mean_entropy"] for r in records])
    mp_s = np.array([r["one_minus_min_p"] for r in records])
    res["entropy_error_auroc"] = round(auroc_score(errs, ent_s), 4)
    res["minp_error_auroc"] = round(auroc_score(errs, mp_s), 4)

    order = np.argsort(ent_s)
    sel = {}
    for esc_pct in (0, 10, 15, 20, 25, 30):
        keep_n = int(round(len(records) * (1.0 - esc_pct / 100.0)))
        kept_acc = float(np.mean([records[j]["ast_ok"] for j in order[:keep_n]])) * 100 if keep_n > 0 else 100.0
        sel[f"esc_{esc_pct}pct_kept_acc"] = round(kept_acc, 2)
        sel[f"esc_{esc_pct}pct_ent_thresh"] = round(float(ent_s[order[keep_n - 1]]), 4) if keep_n > 0 else 0.0
    res["selective_acc"] = sel
    return res, records


def train_arm(arm_name, encoded_train, eval_data, tok, epochs=2, micro_bs=2, grad_accum=8, lr=2e-4, lambda_eq=0.05):
    print("\n" + "=" * 80)
    print(f"TRAINING ARM: {arm_name} | N={len(encoded_train)} | epochs={epochs} | eff_bs={micro_bs*grad_accum}")
    print("=" * 80)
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
    # Cast LoRA params to fp32 for stable AMP fp16 GradScaler training on T4
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    graft = None
    hook_handle = None
    param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": lr, "weight_decay": 0.01}]
    if arm_name == "dalembert_s2_loop":
        graft = DAlembertSpinorLoopGraft(d_model=model.config.hidden_size, n_heads=48, n_ticks=6, hidden_mlp=256).to(DEVICE)
        hook_handle = attach_dalembert_graft(model, graft, layer_idx=13)
        param_groups.append({"params": list(graft.parameters()), "lr": lr * 2.5, "weight_decay": 0.01})

    n_train_params = sum(p.numel() for g in param_groups for p in g["params"])
    print(f"  Trainable params: {n_train_params/1e6:.2f}M" + (f" (graft={sum(p.numel() for p in graft.parameters())/1e6:.2f}M)" if graft else ""))

    opt = torch.optim.AdamW(param_groups)
    total_opt_steps = max(1, (len(encoded_train) // (micro_bs * grad_accum)) * epochs)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(10, total_opt_steps // 15), num_training_steps=total_opt_steps)
    scaler = torch.amp.GradScaler("cuda")

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    t0 = time.time()
    opt_step = 0
    for ep in range(epochs):
        random.shuffle(encoded_train)
        model.train()
        if graft is not None:
            graft.train()
        opt.zero_grad(set_to_none=True)
        run_ce, run_eq, n_acc = 0.0, 0.0, 0
        for start in range(0, len(encoded_train) - micro_bs + 1, micro_bs):
            batch = encoded_train[start:start + micro_bs]
            input_ids, attn_mask, labels = collate_batch(batch, pad_id)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
                ce_loss = out.loss
                eq_loss = torch.tensor(0.0, device=DEVICE)
                if graft is not None and graft.last_eq_vel is not None:
                    # Apply D'Alembert velocity penalty strictly on assistant target tokens!
                    tgt_mask = (labels != -100).float()
                    if tgt_mask.sum() > 0:
                        eq_loss = (graft.last_eq_vel.pow(2) * tgt_mask).sum() / tgt_mask.sum()
                loss = (ce_loss + lambda_eq * eq_loss) / grad_accum

            scaler.scale(loss).backward()
            run_ce += float(ce_loss.item())
            run_eq += float(eq_loss.item())
            n_acc += 1

            if n_acc == grad_accum:
                scaler.unscale_(opt)
                all_p = [p for g in param_groups for p in g["params"]]
                torch.nn.utils.clip_grad_norm_(all_p, 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step % 100 == 0 or opt_step == total_opt_steps:
                    print(
                        f"  [ep {ep+1}/{epochs} | step {opt_step:4d}/{total_opt_steps}] "
                        f"CE={run_ce/n_acc:.4f} | EqVel={run_eq/n_acc:.5f} | lr={sched.get_last_lr()[0]:.2e} | {time.time()-t0:.0f}s"
                    )
                run_ce, run_eq, n_acc = 0.0, 0.0, 0

    train_s = round(time.time() - t0, 1)
    model.gradient_checkpointing_disable()
    model.config.use_cache = True

    # Merge LoRA into base FP16 weights for fast eval & clean export!
    if hook_handle is not None:
        hook_handle.remove()
    merged = model.merge_and_unload().half().to(DEVICE).eval()
    if graft is not None:
        graft.eval()
        hook_handle = attach_dalembert_graft(merged, graft, layer_idx=13)

    out_dir = f"ckpt_{arm_name}"
    os.makedirs(out_dir, exist_ok=True)
    merged.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    if graft is not None:
        torch.save(graft.state_dict(), os.path.join(out_dir, "dalembert_graft.pt"))

    # Evaluate fixed-tick (full depth)
    res_full, recs_full = evaluate_arm(merged, tok, eval_data, label=f"{arm_name}_full", graft=graft, halt_eps=None)
    res_full["train_s"] = train_s

    extra_halts = {}
    if graft is not None:
        for eps in (0.12, 0.06):
            r_h, _ = evaluate_arm(merged, tok, eval_data, label=f"{arm_name}_eps{eps}", graft=graft, halt_eps=eps)
            extra_halts[f"eps_{eps}"] = r_h
            print(
                f"  [ADAPTIVE HALT eps={eps}] AST={r_h['overall_ast_acc']:.1f}% | "
                f"steps E/M/H/A = {r_h['buckets']['easy']['avg_halt_steps']}/"
                f"{r_h['buckets']['medium']['avg_halt_steps']}/"
                f"{r_h['buckets']['hard_multistep']['avg_halt_steps']}/"
                f"{r_h['buckets']['abstain']['avg_halt_steps']}"
            )
        hook_handle.remove()

    del merged, model, opt, sched, graft
    torch.cuda.empty_cache()
    return res_full, extra_halts, recs_full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-train", type=int, default=10000)
    ap.add_argument("--arms", nargs="+", default=["sft_lora", "dalembert_s2_loop"])
    args, _ = ap.parse_known_args()

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    with open("train_tool_10k.jsonl") as f:
        train_rows = [json.loads(line) for line in f]
    if os.path.exists("neutrino_hard_train.jsonl"):
        with open("neutrino_hard_train.jsonl") as f:
            n_rows = [json.loads(line) for line in f]
        print(f"[DISTILL] Merging {len(n_rows)} Neutrino-2 hard distilled traces (3x upsampled) into train!")
        train_rows = train_rows + n_rows * 3
    random.seed(SEED)
    random.shuffle(train_rows)
    train_rows = train_rows[:args.max_train]

    with open("eval_tool_400.jsonl") as f:
        eval_data = [json.loads(line) for line in f]

    print(f"Encoding {len(train_rows)} train examples...")
    encoded_train = encode_dataset(train_rows, tok)
    print(f"Encoded {len(encoded_train)} valid Zero-CoT train examples.")

    all_res = {}
    for arm in args.arms:
        res_full, extra_halts, recs = train_arm(arm, encoded_train, eval_data, tok, epochs=args.epochs)
        all_res[arm] = {"full": res_full, "adaptive_halts": extra_halts}
        with open(f"eval_records_{arm}.json", "w") as f:
            json.dump(recs, f)
        with open("train_arms_summary.json", "w") as f:
            json.dump(all_res, f, indent=2)

    print("\n=== ALL ARMS SUMMARY ===")
    print(json.dumps(all_res, indent=2))
    print("DONE STEP 3 TRAIN STUDENT ARMS")


if __name__ == "__main__":
    main()
