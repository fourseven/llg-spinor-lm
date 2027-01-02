"""Round 13 T4 runner: Zero-Shock Progressive Growth + Differential-LR at Equal Wall-Clock.

Strict equal-wall-clock comparison (TARGET_S = 360.0s, including reallocation/expansion time!)
on R9/R10/R11's exact SHA-256-verified WikiText-103 stream & 80 fixed validation spans
(final param parity = 28,980,516 matching R11 DECAY):
  1. `scratch_full`      (seeds 42, 43): 6L x ff=888 from scratch (timed cosine LR)
  2. `grow_global_cos`   (seed 42)     : 3L x 444 -> 6L x 888 at t=35%, single global cosine LR (Trap 5)
  3. `grow_diff_lr`      (seeds 42, 43): 3L x 444 -> 6L x 888 at t=35%, Differential-LR Birth
                                         (new params get fresh peak cosine LR; old params drop to 0.35x peak
                                         while preserving exact AdamW momentum!)
  4. `grow_freeze_trap1` (seed 42)     : 3L x 444 -> 6L x 888 at t=35%, freezing old params (Trap 1)
"""

import gc
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.r10_equal_flop_isolation.run import digest, parity, r9
from experiments.r11_ttt_vs_3tier.run import BS, STEPS, T, amp, batch, cosine, sweep, validate
from experiments.r13_progressive_growth.growth import GrowableLlamaDecay

clock = time.monotonic
PATH = Path("main.json")
TARGET_S = 360.0
GROW_FRAC = 0.35
PEAK_LR = 6e-4
OLD_LR_MULT = 0.35


def run_arm(mode: str, seed: int, data) -> dict:
    train, val, starts, val_ix, ends, _ = data
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(seed)

    is_grow = mode != "scratch_full"
    model = GrowableLlamaDecay(
        n_layers=3 if is_grow else 6,
        ff=444 if is_grow else 888,
        d=384,
        n_heads=6,
        vocab=50257,
    ).cuda()
    opt = torch.optim.AdamW(
        [{"params": list(model.parameters()), "lr": PEAK_LR, "weight_decay": 0.1}],
        betas=(0.9, 0.95),
    )
    scaler = torch.amp.GradScaler("cuda")
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    rec = {
        "mode": mode,
        "seed": seed,
        "initial_params": sum(p.numel() for p in model.parameters()),
        "target_s": TARGET_S,
        "train_ce": [],
        "skipped": [],
        "validation": [],
        "expansion": None,
    }

    start = clock()
    elapsed = 0.0
    step = 0
    warm_t = None
    grow_t = None
    grow_step = None
    expanded = False

    while elapsed < TARGET_S:
        if step % 500 == 0:
            ppl = validate(model, val, val_ix)
            elapsed = clock() - start
            rec["validation"].append({"step": step, "ppl": round(ppl, 4), "time": round(elapsed, 2)})
            print(f"  [{mode} s={seed}] step={step:4d} val_ppl={ppl:7.2f} t={elapsed:5.1f}s", flush=True)
            if elapsed >= TARGET_S:
                break

        # Trigger zero-shock expansion at t >= GROW_FRAC * TARGET_S (time included in wall-clock!)
        if is_grow and not expanded and elapsed >= GROW_FRAC * TARGET_S:
            t_exp0 = clock()
            # Measure exact zero-shock on a fixed validation batch before/after
            model.eval()
            with torch.no_grad(), amp():
                vx, vy = batch(val, val_ix[0])
                loss_pre = F.cross_entropy(model(vx).flatten(0, 1), vy.flatten()).item()
            old_p, new_p = model.expand_one_way_active(target_layers=6, target_ff=888)
            with torch.no_grad(), amp():
                loss_post = F.cross_entropy(model(vx).flatten(0, 1), vy.flatten()).item()
            model.train()

            # Preserve exact AdamW state on old_p (param group 0 stays old_p!) and add new_p as group 1
            assert len(opt.param_groups) == 1
            opt.param_groups[0]["params"] = old_p
            if mode == "grow_freeze_trap1":
                for p in old_p:
                    p.requires_grad_(False)
            opt.add_param_group({"params": new_p, "lr": PEAK_LR, "weight_decay": 0.1})

            torch.cuda.synchronize()
            exp_ms = (clock() - t_exp0) * 1000.0
            elapsed = clock() - start
            expanded = True
            grow_t = elapsed
            grow_step = step
            rec["expansion"] = {
                "step": step,
                "time_s": round(elapsed, 2),
                "overhead_ms": round(exp_ms, 2),
                "loss_pre": round(loss_pre, 6),
                "loss_post": round(loss_post, 6),
                "abs_shock": abs(loss_post - loss_pre),
                "old_params": sum(p.numel() for p in old_p),
                "new_params": sum(p.numel() for p in new_p),
            }
            print(
                f"  >>> [{mode} s={seed}] EXPANDED at step={step} t={elapsed:.1f}s "
                f"(overhead={exp_ms:.1f}ms, |dL0|={abs(loss_post - loss_pre):.2e})",
                flush=True,
            )

        if step == 100:
            warm_t = elapsed

        # Compute LR per param group
        if step < 100:
            f_global = (step + 1) / 100.0
        else:
            w = warm_t if warm_t is not None else 0.0
            f_global = cosine((elapsed - w) / max(TARGET_S - w, 1.0))

        if not expanded:
            opt.param_groups[0]["lr"] = PEAK_LR * f_global
        elif mode == "grow_global_cos":
            opt.param_groups[0]["lr"] = PEAK_LR * f_global
            opt.param_groups[1]["lr"] = PEAK_LR * f_global
        elif mode == "grow_diff_lr":
            # Pre-existing params: recalibration schedule (0.35x peak cosine from grow_t -> TARGET_S)
            post_prog = (elapsed - grow_t) / max(TARGET_S - grow_t, 1.0)
            steps_since = step - grow_step
            f_new_warm = min(1.0, (steps_since + 1) / 50.0)
            opt.param_groups[0]["lr"] = PEAK_LR * OLD_LR_MULT * cosine(post_prog)
            opt.param_groups[1]["lr"] = PEAK_LR * f_new_warm * cosine(post_prog)
        elif mode == "grow_freeze_trap1":
            post_prog = (elapsed - grow_t) / max(TARGET_S - grow_t, 1.0)
            steps_since = step - grow_step
            f_new_warm = min(1.0, (steps_since + 1) / 50.0)
            opt.param_groups[0]["lr"] = 0.0
            opt.param_groups[1]["lr"] = PEAK_LR * f_new_warm * cosine(post_prog)

        x, y = batch(train, starts[step])
        opt.zero_grad(set_to_none=True)
        with amp():
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.flatten())
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0
        ).item()
        if not math.isfinite(norm):
            rec["skipped"].append(step)
        rec["train_ce"].append(round(loss.item(), 5))
        scaler.step(opt)
        scaler.update()
        torch.cuda.synchronize()

        step += 1
        elapsed = clock() - start
        if step % 250 == 0 and step % 500 != 0:
            print(f"  [{mode} s={seed}] step={step:4d} ce={loss.item():.4f} t={elapsed:5.1f}s", flush=True)

    rec["final_params"] = sum(p.numel() for p in model.parameters())
    assert rec["final_params"] == 28980516
    rec["steps"] = step
    rec["tokens"] = step * T * BS
    rec["train_s"] = round(elapsed, 3)
    rec["tok_s"] = round(rec["tokens"] / elapsed, 1)
    rec["peak_bytes"] = torch.cuda.max_memory_allocated()
    rec["fixed"] = sweep(model, val, ends)
    rec["wall_s"] = round(clock() - start, 2)

    print(
        f">>> DONE {mode} (s={seed}): steps={step} ({rec['tokens']/1e6:.2f}M tok) "
        f"| train_s={rec['train_s']:.1f}s | PPL@256={rec['fixed']['256']['ppl']:.2f} "
        f"| PPL@2048={rec['fixed']['2048']['ppl']:.2f}",
        flush=True,
    )
    del model, opt, scaler
    gc.collect()
    torch.cuda.empty_cache()
    return rec


def main():
    t0 = clock()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    env = {
        "gpu": torch.cuda.get_device_name(),
        "pytorch": str(torch.__version__),
        "cuda": torch.version.cuda,
    }
    print("R13 env:", env, flush=True)
    data = r9.data()
    info = parity(
        data, json.loads(Path("results/r9_cirno_spin_d1/metrics.json").read_text())
    )
    starts = torch.randint(
        0,
        len(data[0]) - T - 1,
        (8000, BS),
        generator=torch.Generator().manual_seed(12345),
    )
    assert torch.equal(starts[:STEPS], data[2])
    data = (*data[:2], starts, *data[3:])

    out = {
        "env": env,
        "data": info,
        "extended_sha256": digest(starts),
        "config": {
            "target_s": TARGET_S,
            "grow_frac": GROW_FRAC,
            "peak_lr": PEAK_LR,
            "old_lr_mult": OLD_LR_MULT,
        },
        "runs": {},
    }

    def save():
        out["wall_s"] = round(clock() - t0, 2)
        tmp = PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, allow_nan=False))
        tmp.replace(PATH)

    schedule = [
        ("scratch_full", 42),
        ("grow_global_cos", 42),
        ("grow_diff_lr", 42),
        ("grow_freeze_trap1", 42),
        ("scratch_full", 43),
        ("grow_diff_lr", 43),
    ]
    for mode, seed in schedule:
        key = f"{mode}_{seed}"
        out["runs"][key] = run_arm(mode, seed, data)
        save()

    print(f"DONE R13 in {out['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
