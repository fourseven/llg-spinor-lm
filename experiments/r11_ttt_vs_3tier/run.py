"""T4 runner. Atomic raw results after each model. Run via colab.py."""

import gc
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.r10_equal_flop_isolation.run import digest, parity, r9

from . import synthetic as syn
from .models import DECAY, LINEAR, MLP, MODES, TIER, Model

T, BS, STEPS = r9.T, r9.BS, r9.STEPS
clock = time.monotonic
B_SECONDS = 60
PATH = Path("main.json")


def setup(mode, seed, small):
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(seed)
    model = Model(mode, small).cuda()
    groups = [
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if ("hash_table" in n) == is_table
            ],
            "lr": lr,
            "weight_decay": wd,
        }
        for is_table, lr, wd in [(False, 6e-4, 0.1), (True, 0.0018, 0.0)]
    ]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda")
    record = {
        "mode": mode,
        "seed": seed,
        "params": sum(p.numel() for p in model.parameters()),
        "widths": model.widths,
        "train_ce": [],
        "grad_norm": [],
        "skipped": [],
        "validation": [],
    }
    assert record["params"] == (1795800 if small else 28980516)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    return model, opt, scaler, record


def batch(src, ix, length=T):
    tokens = src[ix[:, None] + torch.arange(length + 1)].long().cuda()
    return tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()


def amp():
    return torch.autocast("cuda", dtype=torch.float16)


def train_step(state, x, y, factor, small=False):
    model, opt, scaler, r = state
    for group, lr in zip(opt.param_groups, (6e-4, 0.0018)):
        group["lr"] = lr * factor
    opt.zero_grad(set_to_none=True)
    with amp():
        logits = model(x)
        if small:
            logits = logits[:, -1]
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.flatten())
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
    if not math.isfinite(norm):
        r["skipped"].append(len(r["train_ce"]))
    r["train_ce"].append(loss.item())
    r["grad_norm"].append(norm if math.isfinite(norm) else None)
    scaler.step(opt)
    scaler.update()
    torch.cuda.synchronize()


@torch.no_grad()
def validate(model, val, val_ix):
    model.eval()
    losses = []
    for ix in val_ix[:20]:
        with amp():
            x, y = batch(val, ix)
            logits = model(x)
            losses.append(F.cross_entropy(logits.flatten(0, 1), y.flatten()).item())
    model.train()
    return math.exp(sum(losses) / len(losses))


@torch.no_grad()
def sweep(model, val, ends):
    model.eval()
    out = {}
    for length in syn.LENGTHS:
        ce = []
        for e in ends.split(4096 // length):
            x, y = batch(val, e - length, length)
            with amp():
                logits = model(x)
                losses = F.cross_entropy(
                    logits[:, -T:].reshape(-1, 50257),
                    y[:, -T:].reshape(-1),
                    reduction="none",
                )
            ce.extend(losses.view(-1, T).mean(-1).tolist())
        out[str(length)] = {"ppl": math.exp(sum(ce) / len(ce)), "span_ce": ce}
    return out


def cosine(progress):
    return 0.1 + 0.45 * (1 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))


def finish(r, seconds, target):
    steps = len(r["train_ce"])
    r.update(
        steps=steps,
        tokens=steps * T * BS,
        train_s=seconds,
        target_s=target,
        tok_s=steps * T * BS / seconds,
        peak_bytes=torch.cuda.max_memory_allocated(),
    )


def wiki(mode, seed, data, target=None, resume=None):
    train, val, starts, val_ix, ends, _ = data
    state = setup(mode, seed, False)
    model, opt, scaler, r = state
    offset = 0.0
    i = 0
    if resume:
        saved = torch.load(mode + ".pt", weights_only=True)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        scaler.load_state_dict(saved["amp"])
        del saved
        for k in ("train_ce", "skipped", "grad_norm", "validation"):
            r[k] = list(resume[k])
        offset = resume["train_s"]
        i = STEPS
    r["schedule"] = (
        "resume_floor" if resume else ("timed_cosine" if target else "step_cosine")
    )
    torch.cuda.synchronize()
    start = clock()
    elapsed = offset
    warm = None
    while True:
        if i % 500 == 0 and not (i == STEPS and resume):
            ppl = validate(model, val, val_ix)
            elapsed = offset + clock() - start
            r["validation"].append({"step": i, "ppl": ppl, "time": elapsed})
            print(mode, seed, i, ppl, round(elapsed, 2), flush=True)
        if (target is None and i == STEPS) or (
            target is not None and elapsed >= target
        ):
            break
        if i == 100:
            warm = elapsed
        if i < 100:
            factor = (i + 1) / 100
        elif resume:
            factor = 0.1
        elif target is None:
            factor = cosine((i - 100) / (STEPS - 100))
        else:
            factor = cosine((elapsed - warm) / (target - warm))
        train_step(state, *batch(train, starts[i]), factor)
        i += 1
        elapsed = offset + clock() - start
        if i % 100 == 0 and i % 500 != 0:
            print(mode, seed, i, round(elapsed, 2), flush=True)
        if target and elapsed >= target:
            break
    finish(r, elapsed, target)
    if target is None and seed == 42:
        torch.save(
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "amp": scaler.state_dict(),
            },
            mode + ".pt",
        )
    r["fixed"] = sweep(model, val, ends)
    r["wall_s"] = offset + clock() - start
    print(
        mode,
        seed,
        r["steps"],
        r["train_s"],
        {k: v["ppl"] for k, v in r["fixed"].items()},
        flush=True,
    )
    return r


def synthetic(mode, test, held):
    state = setup(mode, 42, True)
    model, _opt, _scaler, r = state
    start = clock()
    i = 0
    elapsed = 0
    while elapsed < B_SECONDS:
        x, y = syn.generate("train", 256, i)
        assert syn.fingerprints(x).isdisjoint(held)
        factor = min(1.0, (i + 1) / 50) * cosine(elapsed / B_SECONDS)
        train_step(state, x.cuda(), y.cuda(), factor, True)
        i += 1
        elapsed = clock() - start
        if i % 250 == 0:
            print(mode, "synthetic", i, elapsed, flush=True)
    finish(r, elapsed, B_SECONDS)
    r["scores"] = {}
    model.eval()
    with torch.no_grad():
        for t, (x, y) in test.items():
            predictions = []
            for chunk in x.split(8192 // t):
                with amp():
                    pred = model(chunk.cuda())[:, -1].argmax(-1)
                predictions.extend(pred.tolist())
            hits = torch.tensor(predictions) == y
            r["scores"][str(t)] = {
                "predictions": predictions,
                "truth": y.tolist(),
                "per_task": syn.N,
                "copy": hits[::2].sum().item(),
                "overwrite": hits[1::2].sum().item(),
            }
            print(mode, t, hits[::2].sum().item(), hits[1::2].sum().item(), flush=True)
    r["wall_s"] = clock() - start
    return r


def main(seconds):
    start = clock()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    env = {
        "gpu": torch.cuda.get_device_name(),
        "pytorch": str(torch.__version__),
        "cuda": torch.version.cuda,
    }
    assert "T4" in env["gpu"]
    print(env, flush=True)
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
        "wiki": {},
        "synthetic": {},
    }

    def save():
        out["wall_s"] = clock() - start
        tmp = PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, allow_nan=False))
        tmp.replace(PATH)

    save()
    print("Verified archived token, evaluation and training digests", flush=True)
    a = out["wiki"]
    for mode in (MLP, LINEAR, DECAY, TIER):
        a[mode + "_42"] = wiki(mode, 42, data)
        save()
    best = out["best_ttt"] = min(
        (LINEAR, MLP), key=lambda m: a[m + "_42"]["fixed"]["2048"]["ppl"]
    )
    target = out["target_s"] = max(a[m + "_42"]["train_s"] for m in (LINEAR, MLP))
    faster = [m for m in MODES if a[m + "_42"]["train_s"] < target]
    # Prefer fresh, re-annealed control runs. If necessary, continue the fixed-token
    # checkpoints at the terminal LR. Decide from runtime only, before timed scoring.
    remaining = seconds - (clock() - start)
    seed_time = sum(a[m + "_42"]["wall_s"] for m in (best, TIER, DECAY))
    reserve = (
        seed_time * 1.08
        + 530
        + sum(target - a[m + "_42"]["train_s"] + 35 for m in faster)
    )
    fresh = remaining > reserve + sum(
        a[m + "_42"]["train_s"] for m in faster if m in (DECAY, TIER)
    )
    print(
        "time budget",
        remaining,
        "reserve",
        reserve,
        "retrain controls",
        fresh,
        flush=True,
    )
    for mode in faster:
        resume = None if fresh and mode in (DECAY, TIER) else a[mode + "_42"]
        a[mode + "_time"] = wiki(mode, 42, data, target, resume)
        save()
    test = syn.evaluation()
    held = set().union(*(syn.fingerprints(x) for x, y in test.values()))
    assert len(held) == syn.N * 8
    for mode in MODES:
        out["synthetic"][mode] = synthetic(mode, test, held)
        save()
    for mode in (best, TIER, DECAY):
        a[mode + "_43"] = wiki(mode, 43, data)
        save()
    print("DONE", out["wall_s"], flush=True)


if __name__ == "__main__":
    main(float(sys.argv[1]))
