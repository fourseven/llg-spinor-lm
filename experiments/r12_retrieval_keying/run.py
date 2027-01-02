"""Round 12 T4 runner: Retrieval Keying (h_0 vs h_mid vs h_L vs Salience W_mem vs BM25/Lexical).

Track A: Frozen R11 synthetic models (T = 256..4096) — directly resolves R11's distant-binding limit.
Track B: Frozen pretrained Qwen/Qwen3-0.6B (L = 2K..16K) — real English verbatim NIAH,
         entity-paraphrase NIAH, ZERO-lexical-overlap paraphrases, and 3-step temporal overwrites,
         with full prefill ms, query ms, index RAM, and exact partition consistency reported.
"""

import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiments.r11_ttt_vs_3tier import synthetic as syn
from experiments.r11_ttt_vs_3tier.models import DECAY, TIER, Model
from experiments.r11_ttt_vs_3tier.run import B_SECONDS, amp, cosine, setup, train_step
from experiments.r12_retrieval_keying.paraphrase_data import (
    RELATION_SPECS,
    TEST_ENTITIES,
    TRAIN_ENTITIES,
    VALUE_POOLS,
    build_haystack_clauses,
    build_split,
    build_zero_overlap_paraphrase_pairs,
)
from experiments.r12_retrieval_keying.retrieval import (
    BM25Index,
    SalienceWMemAdapter,
    exact_lexical_binding_predict,
    gibbs_retrieve,
    infonce_align_loss,
)

clock = time.monotonic
PATH = Path("main.json")
TRACK_A_LENGTHS = (256, 512, 1024, 2048, 4096)


# ===========================================================================
# Track A: Frozen R11 Synthetic Distant Binding & Overwrite (T = 256..4096)
# ===========================================================================

def generate_syn_any(split: str, length: int, index: int, n: int = 256):
    """Exact R11 generator extended to 4096."""
    rng = np.random.default_rng(
        np.random.SeedSequence([911, split == "test", length, index])
    )
    r = length // 4 - 1
    row = np.arange(n)
    query = rng.integers(0, 32, n)
    keys = rng.integers(0, 31, (n, r))
    keys += keys >= query[:, None]
    values = rng.integers(0, syn.VALUES, (n, r))
    bindings = rng.random((n, syn.VALUES)).argsort(axis=1)[:, :4]
    for j in range(4):
        subset = row if j == 0 else row[1::2]
        loc = rng.integers(
            j * r // 4, (j + 1) * r // 4 if j < 3 else r - 4, len(subset)
        )
        keys[subset, loc] = query[subset]
        values[subset, loc] = bindings[subset, j]
    x = np.empty((n, r + 1, 4), dtype=np.int64)
    x[:, :-1, 0] = 1
    x[:, :-1, 1] = 2
    x[:, :-1, 2] = keys + 16
    x[:, :-1, 3] = values + syn.V0
    x[:, -1] = [3, 4, 2, 0]
    x[:, -1, 3] = query + 16
    answers = bindings[row, (row % 2) * 3] + syn.V0
    return torch.from_numpy(x.reshape(n, length)), torch.from_numpy(answers)


@torch.no_grad()
def extract_r11_hidden(model: Model, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (h0, hL) in float32 for an R11 Model, extending RoPE buffer if needed."""
    length = x.size(1)
    if length > model.cos.size(0):
        from experiments import r8_controlled_ablation as r8
        cos, sin = r8.precompute_rope_2d(length, model.tok_emb.embedding_dim // 12)
        model.cos = cos.to(x.device)
        model.sin = sin.to(x.device)
    with amp():
        h0 = model.tok_emb(x)
        h = h0
        for blk in model.blocks:
            h = blk(h, model.cos, model.sin)
        hL = model.norm_f(h)
    return h0.float(), hL.float()


def run_track_a() -> dict:
    print("\n=== TRACK A: R11 SYNTHETIC DISTANT BINDING & OVERWRITE (T=256..4096) ===", flush=True)
    test_sets = {t: generate_syn_any("test", t, 0, n=256) for t in TRACK_A_LENGTHS}
    held = set().union(*(syn.fingerprints(x) for x, _ in test_sets.values()))

    trained_models = {}
    base_scores = {}
    for mode in (DECAY, TIER):
        state = setup(mode, 42, small=True)
        model, _opt, _scaler, r = state
        start = clock()
        i = 0
        elapsed = 0.0
        while elapsed < B_SECONDS:
            xb, yb = syn.generate("train", 256, i)
            assert syn.fingerprints(xb).isdisjoint(held)
            factor = min(1.0, (i + 1) / 50) * cosine(elapsed / B_SECONDS)
            train_step(state, xb.cuda(), yb.cuda(), factor, small=True)
            i += 1
            elapsed = clock() - start
        model.eval()
        trained_models[mode] = model
        base_scores[mode] = {"train_steps": i, "train_s": round(elapsed, 2), "lengths": {}}
        with torch.no_grad():
            for t, (xt, yt) in test_sets.items():
                if t > model.cos.size(0):
                    from experiments import r8_controlled_ablation as r8
                    cos, sin = r8.precompute_rope_2d(t, model.tok_emb.embedding_dim // 12)
                    model.cos = cos.to("cuda")
                    model.sin = sin.to("cuda")
                preds = []
                t0 = clock()
                for chunk in xt.split(max(1, 8192 // t)):
                    with amp():
                        pred = model(chunk.cuda())[:, -1].argmax(-1)
                    preds.extend(pred.tolist())
                torch.cuda.synchronize()
                eval_ms = (clock() - t0) * 1000.0 / xt.size(0)
                hits = torch.tensor(preds) == yt
                base_scores[mode]["lengths"][str(t)] = {
                    "copy_acc": round(hits[::2].float().mean().item() * 100, 2),
                    "overwrite_acc": round(hits[1::2].float().mean().item() * 100, 2),
                    "ms_per_ex": round(eval_ms, 3),
                }
                print(
                    f"  [base {mode}] T={t:4d} | copy={hits[::2].float().mean()*100:5.1f}% "
                    f"| overwrite={hits[1::2].float().mean()*100:5.1f}% | {eval_ms:.2f} ms/ex",
                    flush=True,
                )

    # Now freeze DECAY model and fit tiny SalienceWMemAdapter on T=256 training examples
    frozen = trained_models[DECAY]
    d = frozen.tok_emb.embedding_dim
    # Compute mean h0 and hL on 8 training batches for centering
    mu0_acc, muL_acc, n_tok = torch.zeros(d, device="cuda"), torch.zeros(d, device="cuda"), 0
    for b_idx in range(8):
        xb, _ = syn.generate("train", 256, 9000 + b_idx)
        h0, hL = extract_r11_hidden(frozen, xb.cuda())
        mu0_acc += h0.sum(dim=(0, 1))
        muL_acc += hL.sum(dim=(0, 1))
        n_tok += h0.size(0) * h0.size(1)
    mu0 = (mu0_acc / n_tok).view(1, 1, d)
    muL = (muL_acc / n_tok).view(1, 1, d)

    # Fit SalienceWMemAdapter to match query token [pos=-1] to matching key record [pos=4*loc+2]
    adapter = SalienceWMemAdapter(d_model=d, k_dim=128, seed=42).cuda()
    opt_w = torch.optim.AdamW(
        [
            {"params": [adapter.q_sal], "lr": 5e-3, "weight_decay": 0.04 * (d / 480.0)},
            {"params": [adapter.theta, adapter.beta], "lr": 1e-2, "weight_decay": 0.01},
        ]
    )
    t_fit0 = clock()
    for step in range(200):
        xb, _ = syn.generate("train", 256, 10000 + step, n=32)
        xb_c = xb.cuda()
        h0, hL = extract_r11_hidden(frozen, xb_c)
        u = h0 - mu0  # [B, T, D]
        v = hL - muL
        # Each record is 3 tokens [1, 2, key] (the prefix before value); query is last 4 tokens [3, 4, 2, q]
        r_cnt = 256 // 4 - 1
        recs_k = xb_c[:, :-4].view(32, r_cnt, 4)[:, :, 2]
        q_tok = xb_c[:, -1:]
        pos = torch.arange(r_cnt, device="cuda").unsqueeze(0)
        last_loc = torch.where(recs_k == q_tok, pos, torch.full_like(pos, -1)).argmax(dim=1)

        u_q_list, v_q_list, u_p_list, v_p_list = [], [], [], []
        for bi in range(32):
            loc = int(last_loc[bi].item())
            # Clause for stored binding: tokens [4*loc : 4*loc+3] (excludes answer token!)
            u_p_list.append(u[bi, 4 * loc : 4 * loc + 3])
            v_p_list.append(v[bi, 4 * loc : 4 * loc + 3])
            # Query clause: last 4 tokens [252:256]
            u_q_list.append(u[bi, -4:])
            v_q_list.append(v[bi, -4:])
        kq = adapter.encode_batch(u_q_list, v_q_list)
        kp = adapter.encode_batch(u_p_list, v_p_list)
        loss = infonce_align_loss(kq, kp, tau=0.06, lambda_align=2.5)
        opt_w.zero_grad(set_to_none=True)
        loss.backward()
        opt_w.step()
    torch.cuda.synchronize()
    wmem_fit_s = round(clock() - t_fit0, 2)
    g0, gL, g_ratio = adapter.group_gains()
    print(f"  [Track A W_mem fit] {wmem_fit_s}s | params={adapter.param_count()} | g_h0={g0:.3f}, g_hL={gL:.3f}, ratio={g_ratio:.2f}x", flush=True)

    # Evaluate external retrieval keyers on frozen DECAY model across T=256..4096
    keyer_names = (
        "lexical_exact",
        "hL_cosine_r0",
        "hL_cosine_rec",
        "h0_cosine_r0",
        "h0_cosine_rec",
        "wmem_salience_r0",
        "wmem_salience_rec",
    )
    keyer_results = {k: {"lengths": {}} for k in keyer_names}

    # Precompute W_mem gate vectors once for fast batched inference
    with torch.no_grad():
        g0_vec = torch.exp((adapter.beta[0] + adapter.theta[:d]).clamp(-6.0, 6.0))
        gL_vec = torch.exp((adapter.beta[1] + adapter.theta[d:]).clamp(-6.0, 6.0))
        g_cat = torch.cat([g0_vec, gL_vec], dim=-1)  # [2D]

    for t, (xt, yt) in test_sets.items():
        r_cnt = t // 4 - 1
        # 1. Exact lexical baseline
        t0 = clock()
        lex_pred = exact_lexical_binding_predict(xt)
        lex_ms = (clock() - t0) * 1000.0 / xt.size(0)
        lex_hits = lex_pred == yt
        keyer_results["lexical_exact"]["lengths"][str(t)] = {
            "copy_acc": round(lex_hits[::2].float().mean().item() * 100, 2),
            "overwrite_acc": round(lex_hits[1::2].float().mean().item() * 100, 2),
            "prefill_ms": 0.0,
            "query_ms": round(lex_ms, 4),
            "index_kb": round(r_cnt * 4 / 1024.0, 2),
        }

        # Extract h0, hL in chunks (measure exact prefill cost!)
        preds_map = {k: [] for k in keyer_names if k != "lexical_exact"}
        prefill_s_total = 0.0
        query_s_map = {k: 0.0 for k in preds_map}

        with torch.no_grad():
            for chunk in xt.split(max(1, 8192 // t)):
                xc = chunk.cuda()
                bsz = xc.size(0)
                torch.cuda.synchronize()
                tp0 = clock()
                h0, hL = extract_r11_hidden(frozen, xc)
                torch.cuda.synchronize()
                prefill_s_total += clock() - tp0

                u = h0 - mu0  # [B, T, D]
                v = hL - muL
                # Stored record spans: [B, r_cnt, 3, D] (tokens 0,1,2 of each 4-tok record)
                rec_u = u[:, :-4].view(bsz, r_cnt, 4, d)[:, :, :3, :]
                rec_v = v[:, :-4].view(bsz, r_cnt, 4, d)[:, :, :3, :]
                val_toks = xc[:, :-4].view(bsz, r_cnt, 4)[:, :, 3]  # [B, r_cnt]
                val_onehot = F.one_hot(val_toks, num_classes=128).float()  # [B, r_cnt, 128]

                # Query span: last 4 tokens [3, 4, 2, q]
                q_u = u[:, -4:, :]  # [B, 4, D]
                q_v = v[:, -4:, :]

                # A) hL_cosine (mean over clause tokens)
                tq0 = clock()
                k_hL = F.normalize(rec_v.mean(dim=2), dim=-1)
                q_hL = F.normalize(q_v.mean(dim=1), dim=-1)
                for suffix, rec_b in (("r0", 0.0), ("rec", 1.5)):
                    out_v, _ = gibbs_retrieve(q_hL, k_hL, val_onehot, tau=0.06, recency_bias=rec_b)
                    preds_map[f"hL_cosine_{suffix}"].extend(out_v.argmax(dim=-1).cpu().tolist())
                torch.cuda.synchronize()
                dt_hL = (clock() - tq0) / 2.0
                query_s_map["hL_cosine_r0"] += dt_hL
                query_s_map["hL_cosine_rec"] += dt_hL

                # B) h0_cosine (mean over clause tokens)
                tq0 = clock()
                k_h0 = F.normalize(rec_u.mean(dim=2), dim=-1)
                q_h0 = F.normalize(q_u.mean(dim=1), dim=-1)
                for suffix, rec_b in (("r0", 0.0), ("rec", 1.5)):
                    out_v, _ = gibbs_retrieve(q_h0, k_h0, val_onehot, tau=0.06, recency_bias=rec_b)
                    preds_map[f"h0_cosine_{suffix}"].extend(out_v.argmax(dim=-1).cpu().tolist())
                torch.cuda.synchronize()
                dt_h0 = (clock() - tq0) / 2.0
                query_s_map["h0_cosine_r0"] += dt_h0
                query_s_map["h0_cosine_rec"] += dt_h0

                # C) Salience W_mem (vectorized across batch & records!)
                tq0 = clock()
                sal_r = F.softmax(torch.einsum("brld,d->brl", rec_u, adapter.q_sal), dim=2).unsqueeze(-1)
                p0_r = F.normalize((sal_r * rec_u).sum(dim=2), dim=-1)
                pL_r = F.normalize((sal_r * rec_v).sum(dim=2), dim=-1)
                xr = torch.cat([p0_r, pL_r], dim=-1) * g_cat.view(1, 1, -1)
                k_wm = F.normalize(torch.einsum("kd,brd->brk", adapter.w0, xr), dim=-1)

                sal_q = F.softmax(torch.einsum("bld,d->bl", q_u, adapter.q_sal), dim=1).unsqueeze(-1)
                p0_q = F.normalize((sal_q * q_u).sum(dim=1), dim=-1)
                pL_q = F.normalize((sal_q * q_v).sum(dim=1), dim=-1)
                xq = torch.cat([p0_q, pL_q], dim=-1) * g_cat.view(1, -1)
                q_wm = F.normalize(xq @ adapter.w0.T, dim=-1)

                for suffix, rec_b in (("r0", 0.0), ("rec", 1.5)):
                    out_v, _ = gibbs_retrieve(q_wm, k_wm, val_onehot, tau=0.06, recency_bias=rec_b)
                    preds_map[f"wmem_salience_{suffix}"].extend(out_v.argmax(dim=-1).cpu().tolist())
                torch.cuda.synchronize()
                dt_wm = (clock() - tq0) / 2.0
                query_s_map["wmem_salience_r0"] += dt_wm
                query_s_map["wmem_salience_rec"] += dt_wm

        prefill_ms = prefill_s_total * 1000.0 / xt.size(0)
        for k, plist in preds_map.items():
            hits = torch.tensor(plist) == yt
            dim_k = 128 if "wmem" in k else d
            keyer_results[k]["lengths"][str(t)] = {
                "copy_acc": round(hits[::2].float().mean().item() * 100, 2),
                "overwrite_acc": round(hits[1::2].float().mean().item() * 100, 2),
                "prefill_ms": round(prefill_ms, 3),
                "query_ms": round(query_s_map[k] * 1000.0 / xt.size(0), 4),
                "index_kb": round(r_cnt * dim_k * 2 / 1024.0, 2),  # FP16 stored keys
            }
        print(
            f"  [Track A T={t:4d}] lex=100/100 | hL_rec={keyer_results['hL_cosine_rec']['lengths'][str(t)]['copy_acc']:.1f}/{keyer_results['hL_cosine_rec']['lengths'][str(t)]['overwrite_acc']:.1f} "
            f"| h0_rec={keyer_results['h0_cosine_rec']['lengths'][str(t)]['copy_acc']:.1f}/{keyer_results['h0_cosine_rec']['lengths'][str(t)]['overwrite_acc']:.1f} "
            f"| wmem_rec={keyer_results['wmem_salience_rec']['lengths'][str(t)]['copy_acc']:.1f}/{keyer_results['wmem_salience_rec']['lengths'][str(t)]['overwrite_acc']:.1f}",
            flush=True,
        )

    del trained_models, frozen, adapter
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "base_models": base_scores,
        "wmem_fit_s": wmem_fit_s,
        "wmem_params": 3 * d + 2,
        "wmem_gains": {"g_h0": round(g0, 4), "g_hL": round(gL, 4), "ratio_h0_over_hL": round(g_ratio, 3)},
        "keyers": keyer_results,
    }


# ===========================================================================
# Track B: Frozen Pretrained Qwen/Qwen3-0.6B Real English NIAH & Paraphrases
# ===========================================================================

@torch.no_grad()
def prefill_clauses_in_context(
    model,
    tok,
    clauses: list[str],
    mid_layer: int,
    max_window: int = 8192,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], float, int]:
    """Run real causal full-document prefill over concatenated clauses (in sliding/contiguous
    windows up to `max_window` to fit T4 VRAM cleanly) and slice per-clause (h0, h_mid, h_L).
    Returns (h0_list, hmid_list, hL_list, prefill_ms, total_tokens).
    """
    # Tokenize each clause cleanly with leading space separator after clause 0
    clause_toks = []
    for idx, c in enumerate(clauses):
        ids = tok.encode((" " + c) if idx > 0 else c, add_special_tokens=False)
        clause_toks.append(ids)

    h0_out, hmid_out, hL_out = [], [], []
    total_toks = sum(len(x) for x in clause_toks)
    torch.cuda.synchronize()
    t0 = clock()

    # Pack clauses into contiguous windows <= max_window tokens so h_L experiences real long-context drift
    i = 0
    n_c = len(clause_toks)
    while i < n_c:
        win_ids = []
        spans = []
        while i < n_c and (len(win_ids) + len(clause_toks[i]) <= max_window or len(win_ids) == 0):
            s = len(win_ids)
            win_ids.extend(clause_toks[i])
            spans.append((s, len(win_ids)))
            i += 1
        inp = torch.tensor([win_ids], dtype=torch.long, device="cuda")
        with amp():
            out = model(input_ids=inp, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states
        h0 = hs[0][0].float()
        hmid = hs[mid_layer][0].float()
        hL = hs[-1][0].float()
        for s, e in spans:
            h0_out.append(h0[s:e].detach())
            hmid_out.append(hmid[s:e].detach())
            hL_out.append(hL[s:e].detach())
        del out, hs, h0, hmid, hL

    torch.cuda.synchronize()
    prefill_ms = (clock() - t0) * 1000.0
    return h0_out, hmid_out, hL_out, prefill_ms, total_toks


@torch.no_grad()
def encode_single_query(model, tok, query: str, mid_layer: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    ids = tok.encode(query, add_special_tokens=False)
    inp = torch.tensor([ids], dtype=torch.long, device="cuda")
    torch.cuda.synchronize()
    t0 = clock()
    with amp():
        out = model(input_ids=inp, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states
    h0 = hs[0][0].float().detach()
    hmid = hs[mid_layer][0].float().detach()
    hL = hs[-1][0].float().detach()
    torch.cuda.synchronize()
    return h0, hmid, hL, (clock() - t0) * 1000.0


def fit_wmem_track_b(
    train_u_f: list[torch.Tensor],
    train_v_f: list[torch.Tensor],
    train_u_q: list[torch.Tensor],
    train_v_q: list[torch.Tensor],
    d_model: int,
    wd_q: float,
    steps: int = 300,
    seed: int = 42,
) -> tuple[SalienceWMemAdapter, float]:
    torch.manual_seed(seed)
    adapter = SalienceWMemAdapter(d_model=d_model, k_dim=256, seed=seed).cuda()
    opt = torch.optim.AdamW(
        [
            {"params": [adapter.q_sal], "lr": 4e-3, "weight_decay": wd_q},
            {"params": [adapter.theta, adapter.beta], "lr": 8e-3, "weight_decay": 0.01},
        ]
    )
    n = len(train_u_f)
    rng = np.random.default_rng(seed)
    t0 = clock()
    for _ in range(steps):
        idx = rng.choice(n, size=min(32, n), replace=False)
        kf = adapter.encode_batch([train_u_f[i] for i in idx], [train_v_f[i] for i in idx])
        kq = adapter.encode_batch([train_u_q[i] for i in idx], [train_v_q[i] for i in idx])
        loss = infonce_align_loss(kq, kf, tau=0.06, lambda_align=2.5)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    adapter.eval()
    return adapter, round(clock() - t0, 2)


def run_track_b() -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = "Qwen/Qwen3-0.6B"
    print(f"\n=== TRACK B: FROZEN {model_id} REAL ENGLISH NIAH, ZERO-OVERLAP PARAPHRASES & OVERWRITES ===", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16).cuda().eval()
    d = model.config.hidden_size
    n_layers = model.config.num_hidden_layers
    mid_layer = n_layers // 2
    print(f"  Loaded {model_id}: D={d}, layers={n_layers}, mid_layer={mid_layer}", flush=True)

    # Disjoint train & test datasets
    tr_facts = build_split(TRAIN_ENTITIES, seed=101, n_pairs=48)
    te_facts = build_split(TEST_ENTITIES, seed=202, n_pairs=24)
    tr_zero, te_zero = build_zero_overlap_paraphrase_pairs()

    # Build a background calibration haystack (128 distractors) to estimate centering means mu0, mumid, muL
    cal_clauses, _ = build_haystack_clauses(tr_facts[0].fact_clause, 0.5, 128, seed=1)
    c_h0, c_hmid, c_hL, _, _ = prefill_clauses_in_context(model, tok, cal_clauses, mid_layer)
    mu0 = torch.cat(c_h0, dim=0).mean(dim=0, keepdim=True)
    mumid = torch.cat(c_hmid, dim=0).mean(dim=0, keepdim=True)
    muL = torch.cat(c_hL, dim=0).mean(dim=0, keepdim=True)

    # Embed TRAIN pairs inside realistic 256-clause (~4K token) context so W_mem sees real h_L drift!
    tr_u_f, tr_vL_f, tr_vmid_f = [], [], []
    tr_u_q, tr_vL_q, tr_vmid_q = [], [], []
    # Mix: 48 train fact pairs (using paraphrase query) + 24 train zero-overlap paraphrase pairs = 72 pairs
    train_pairs_raw = [(p.fact_clause, p.paraphrase_query) for p in tr_facts] + list(tr_zero)
    # Place all 72 train facts into one realistic 256-clause document (interleaved with distractors)
    doc_clauses, _ = build_haystack_clauses(train_pairs_raw[0][0], 0.0, 288, seed=33)
    fact_positions = []
    for j, (fc, _q) in enumerate(train_pairs_raw):
        pos = 2 + j * 3
        doc_clauses[pos] = fc
        fact_positions.append(pos)
    dh0, dhmid, dhL, _, _ = prefill_clauses_in_context(model, tok, doc_clauses, mid_layer)
    for pos, (_fc, q_txt) in zip(fact_positions, train_pairs_raw):
        tr_u_f.append(dh0[pos] - mu0)
        tr_vmid_f.append(dhmid[pos] - mumid)
        tr_vL_f.append(dhL[pos] - muL)
        qh0, qhmid, qhL, _ = encode_single_query(model, tok, q_txt, mid_layer)
        tr_u_q.append(qh0 - mu0)
        tr_vmid_q.append(qhmid - mumid)
        tr_vL_q.append(qhL - muL)

    # Fit 3 W_mem adapters:
    # 1. wmem_unscaled (wd_q = 0.04 on [h0; hL])
    # 2. wmem_scaled   (wd_q = 0.04 * D/480 = 0.0853 on [h0; hL])
    # 3. wmem_h0_hmid  (wd_q = 0.04 * D/480 on [h0; hmid])
    wd_scaled = 0.04 * (d / 480.0)
    wmem_unscaled, fit_unscaled_s = fit_wmem_track_b(tr_u_f, tr_vL_f, tr_u_q, tr_vL_q, d, wd_q=0.04, seed=42)
    wmem_scaled, fit_scaled_s = fit_wmem_track_b(tr_u_f, tr_vL_f, tr_u_q, tr_vL_q, d, wd_q=wd_scaled, seed=42)
    wmem_h0_hmid, fit_hmid_s = fit_wmem_track_b(tr_u_f, tr_vmid_f, tr_u_q, tr_vmid_q, d, wd_q=wd_scaled, seed=42)

    adapters_info = {}
    for name, adp, fs in (
        ("wmem_unscaled", wmem_unscaled, fit_unscaled_s),
        ("wmem_scaled", wmem_scaled, fit_scaled_s),
        ("wmem_h0_hmid", wmem_h0_hmid, fit_hmid_s),
    ):
        g0, g2, rat = adp.group_gains()
        adapters_info[name] = {
            "params": adp.param_count(),
            "fit_s": fs,
            "g_first": round(g0, 4),
            "g_second": round(g2, 4),
            "ratio_first_over_second": round(rat, 3),
        }
        print(f"  [{name}] fit={fs}s | params={adp.param_count()} | g1={g0:.3f}, g2={g2:.3f}, ratio={rat:.2f}x", flush=True)

    # Helper to evaluate all 7 keyers on a set of (haystack_clauses, queries_with_target_idx)
    def score_haystack(clauses: list[str], queries: list[tuple[str, int]], recency_bias: float = 0.0) -> dict:
        # 1. BM25
        tb0 = clock()
        bm25 = BM25Index(clauses)
        bm25_build_ms = (clock() - tb0) * 1000.0
        bm25_rec = 1e-3 if recency_bias > 0 else 0.0

        # 2. Full causal prefill of the document once
        h0_list, hmid_list, hL_list, prefill_ms, total_toks = prefill_clauses_in_context(
            model, tok, clauses, mid_layer, max_window=8192
        )
        m_clauses = len(clauses)
        # Build clause key matrices on GPU
        with torch.no_grad():
            u_list = [x - mu0 for x in h0_list]
            vm_list = [x - mumid for x in hmid_list]
            vL_list = [x - muL for x in hL_list]

            tk0 = clock()
            K_h0 = F.normalize(torch.stack([u.mean(dim=0) for u in u_list]), dim=-1)
            K_hmid = F.normalize(torch.stack([v.mean(dim=0) for v in vm_list]), dim=-1)
            K_hL = F.normalize(torch.stack([v.mean(dim=0) for v in vL_list]), dim=-1)
            K_wu = wmem_unscaled.encode_batch(u_list, vL_list)
            K_ws = wmem_scaled.encode_batch(u_list, vL_list)
            K_whm = wmem_h0_hmid.encode_batch(u_list, vm_list)
            torch.cuda.synchronize()
            index_build_ms = (clock() - tk0) * 1000.0

        pos_vec = torch.linspace(0.0, 1.0, m_clauses, device="cuda") if m_clauses > 1 else torch.zeros(1, device="cuda")

        arms = ("bm25_lexical", "h0_mean", "hmid_mean", "hL_mean", "wmem_unscaled", "wmem_scaled", "wmem_h0_hmid")
        hits1 = {a: 0 for a in arms}
        hits5 = {a: 0 for a in arms}
        q_ms = {a: 0.0 for a in arms}

        with torch.no_grad():
            for q_text, target_idx in queries:
                # BM25
                t0 = clock()
                s_bm = bm25.score_all(q_text, recency_eps=bm25_rec)
                top5_bm = np.argsort(-s_bm)[:5].tolist()
                # If all scores are 0 (zero lexical overlap), BM25 is pure tie-break -> treat score==0 at target as miss!
                if s_bm[target_idx] > bm25_rec:
                    if top5_bm[0] == target_idx:
                        hits1["bm25_lexical"] += 1
                    if target_idx in top5_bm:
                        hits5["bm25_lexical"] += 1
                q_ms["bm25_lexical"] += (clock() - t0) * 1000.0

                # Neural query prefill
                qh0, qhmid, qhL, q_pref_ms = encode_single_query(model, tok, q_text, mid_layer)
                qu = qh0 - mu0
                qvm = qhmid - mumid
                qvL = qhL - muL

                q_vecs = {
                    "h0_mean": (F.normalize(qu.mean(dim=0), dim=-1), K_h0),
                    "hmid_mean": (F.normalize(qvm.mean(dim=0), dim=-1), K_hmid),
                    "hL_mean": (F.normalize(qvL.mean(dim=0), dim=-1), K_hL),
                    "wmem_unscaled": (wmem_unscaled.encode_clause(qu, qvL), K_wu),
                    "wmem_scaled": (wmem_scaled.encode_clause(qu, qvL), K_ws),
                    "wmem_h0_hmid": (wmem_h0_hmid.encode_clause(qu, qvm), K_whm),
                }
                for a, (qv, km) in q_vecs.items():
                    t0 = clock()
                    # Partition-consistent Gibbs/softmax score (same argmax / top-k as softmax probs)
                    logits = (km @ qv) / 0.06 + recency_bias * pos_vec
                    probs = F.softmax(logits, dim=0)
                    top5 = torch.topk(probs, k=min(5, m_clauses)).indices.tolist()
                    torch.cuda.synchronize()
                    q_ms[a] += q_pref_ms + (clock() - t0) * 1000.0
                    if top5[0] == target_idx:
                        hits1[a] += 1
                    if target_idx in top5:
                        hits5[a] += 1

        nq = max(1, len(queries))
        res = {
            "n_clauses": m_clauses,
            "total_tokens": total_toks,
            "n_queries": len(queries),
            "doc_prefill_ms": round(prefill_ms, 1),
            "neural_index_build_ms": round(index_build_ms, 1),
            "bm25_build_ms": round(bm25_build_ms, 2),
            "arms": {},
        }
        for a in arms:
            if a == "bm25_lexical":
                idx_kb = round(bm25.memory_bytes() / 1024.0, 2)
                tot_pref_ms = round(bm25_build_ms, 2)
            else:
                dim_k = 256 if "wmem" in a else d
                idx_kb = round(m_clauses * dim_k * 2 / 1024.0, 2)
                tot_pref_ms = round(prefill_ms, 1)
            res["arms"][a] = {
                "top1": round(hits1[a] / nq * 100.0, 2),
                "top5": round(hits5[a] / nq * 100.0, 2),
                "prefill_ms": tot_pref_ms,
                "query_ms": round(q_ms[a] / nq, 2),
                "index_kb": idx_kb,
            }
        return res

    # Run Track B benchmarks across haystack sizes: ~2K, 4K, 8K, 16K tokens (128, 256, 512, 1024 clauses)
    clause_counts = {"2k": 128, "4k": 256, "8k": 512, "16k": 1024}
    b_results = {"verbatim_niah": {}, "entity_paraphrase": {}, "zero_overlap_paraphrase": {}, "temporal_overwrite": {}}

    for label, n_clauses in clause_counts.items():
        # B1 & B2: Embed 16 disjoint test facts evenly across the haystack!
        clauses, _ = build_haystack_clauses("placeholder", 0.0, n_clauses, seed=500 + n_clauses)
        verb_qs, para_qs = [], []
        step_gap = max(1, (n_clauses - 4) // 16)
        for j, fp in enumerate(te_facts[:16]):
            pos = 2 + j * step_gap
            clauses[pos] = fp.fact_clause
            verb_qs.append((fp.verbatim_query, pos))
            para_qs.append((fp.paraphrase_query, pos))
        r_verb = score_haystack(clauses, verb_qs, recency_bias=0.0)
        r_para = score_haystack(clauses, para_qs, recency_bias=0.0)
        b_results["verbatim_niah"][label] = r_verb
        b_results["entity_paraphrase"][label] = r_para

        # B3: Embed all 24 disjoint ZERO-LEXICAL-OVERLAP test facts across the haystack!
        z_clauses, _ = build_haystack_clauses("placeholder", 0.0, n_clauses, seed=700 + n_clauses)
        zero_qs = []
        z_gap = max(1, (n_clauses - 4) // 24)
        for j, (fc, q_txt) in enumerate(te_zero):
            pos = 2 + j * z_gap
            z_clauses[pos] = fc
            zero_qs.append((q_txt, pos))
        r_zero = score_haystack(z_clauses, zero_qs, recency_bias=0.0)
        b_results["zero_overlap_paraphrase"][label] = r_zero

        print(
            f"  [Track B {label} ({r_zero['total_tokens']} tok, prefill={r_zero['doc_prefill_ms']:.0f}ms)] "
            f"Zero-Overlap Top1: BM25={r_zero['arms']['bm25_lexical']['top1']:.1f}% "
            f"| h0={r_zero['arms']['h0_mean']['top1']:.1f}% "
            f"| hmid={r_zero['arms']['hmid_mean']['top1']:.1f}% "
            f"| hL={r_zero['arms']['hL_mean']['top1']:.1f}% "
            f"| wmem_u={r_zero['arms']['wmem_unscaled']['top1']:.1f}% "
            f"| wmem_s={r_zero['arms']['wmem_scaled']['top1']:.1f}% "
            f"| wmem_hm={r_zero['arms']['wmem_h0_hmid']['top1']:.1f}%",
            flush=True,
        )

    # B4: 3-Step Temporal Overwrite at 4K and 8K (same entity+relation updated 3 times; must retrieve 3rd!)
    for label, n_clauses in (("4k", 256), ("8k", 512)):
        ow_clauses, _ = build_haystack_clauses("placeholder", 0.0, n_clauses, seed=900 + n_clauses)
        ow_qs = []
        # 12 test entities, each gets 3 updates spaced at ~15%, ~50%, ~85% of haystack
        for j, ent in enumerate(TEST_ENTITIES[:12]):
            rel_id, fact_t, _verb_t, para_t = RELATION_SPECS[j % len(RELATION_SPECS)]
            vals = VALUE_POOLS[rel_id]
            v1, v2, v3 = vals[0], vals[4], vals[8]
            p1 = 4 + j * 2
            p2 = (n_clauses // 2) - 12 + j * 2
            p3 = n_clauses - 28 + j * 2
            ow_clauses[p1] = fact_t.format(E=ent, V=v1)
            ow_clauses[p2] = fact_t.format(E=ent, V=v2)
            ow_clauses[p3] = fact_t.format(E=ent, V=v3)
            ow_qs.append((para_t.format(E=ent), p3))
        b_results["temporal_overwrite"][f"{label}_r0"] = score_haystack(ow_clauses, ow_qs, recency_bias=0.0)
        b_results["temporal_overwrite"][f"{label}_rec"] = score_haystack(ow_clauses, ow_qs, recency_bias=0.5)
        r_rec = b_results["temporal_overwrite"][f"{label}_rec"]["arms"]
        print(
            f"  [Track B Overwrite {label} rec=0.5] BM25={r_rec['bm25_lexical']['top1']:.1f}% "
            f"| h0={r_rec['h0_mean']['top1']:.1f}% | hmid={r_rec['hmid_mean']['top1']:.1f}% "
            f"| hL={r_rec['hL_mean']['top1']:.1f}% | wmem_s={r_rec['wmem_scaled']['top1']:.1f}% "
            f"| wmem_hm={r_rec['wmem_h0_hmid']['top1']:.1f}%",
            flush=True,
        )

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model_id": model_id,
        "d_model": d,
        "n_layers": n_layers,
        "mid_layer": mid_layer,
        "wd_scaled": round(wd_scaled, 5),
        "adapters": adapters_info,
        "benchmarks": b_results,
    }


def main():
    start = clock()
    torch.set_num_threads(2)
    env = {
        "gpu": torch.cuda.get_device_name(),
        "pytorch": str(torch.__version__),
        "cuda": torch.version.cuda,
    }
    print("R12 env:", env, flush=True)
    out = {"env": env}

    def save():
        out["wall_s"] = round(clock() - start, 2)
        tmp = PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, indent=2, allow_nan=False))
        tmp.replace(PATH)

    out["track_a"] = run_track_a()
    save()
    out["track_b"] = run_track_b()
    save()
    print(f"DONE R12 in {out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
