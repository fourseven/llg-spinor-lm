"""Audit the raw T4 download before creating the local results file."""

import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from experiments.r10_equal_flop_isolation.run import digest

from .models import DECAY, LINEAR, MLP, MODES, TIER, Model
from .synthetic import LENGTHS, N, evaluation, fingerprints, generate

OUT = Path("results/r11_ttt_vs_3tier")


def paired(left, right):
    """Descriptive paired span bootstrap, conditional on these trained weights."""
    a, b = [np.array(m["fixed"]["2048"]["span_ce"]) for m in (left, right)]
    rng = np.random.default_rng(2026)
    i = rng.integers(0, 80, size=(10000, 80))
    boot = np.exp(a[i].mean(1)) - np.exp(b[i].mean(1))
    return {
        "ppl_difference": float(np.exp(a.mean()) - np.exp(b.mean())),
        "mean_ce_difference": float((a - b).mean()),
        "span_wins": int((a < b).sum()),
        "span_bootstrap_95": np.quantile(boot, [0.025, 0.975]).tolist(),
    }


def audit_record(r, small):
    model = Model(r["mode"], small)
    assert r["params"] == sum(p.numel() for p in model.parameters())
    assert r["widths"] == model.widths
    assert r["steps"] == len(r["train_ce"]) == len(r["grad_norm"])
    assert r["tokens"] == 8192 * r["steps"]
    assert math.isclose(r["tok_s"], r["tokens"] / r["train_s"])
    assert r["skipped"] == [i for i, v in enumerate(r["grad_norm"]) if v is None]
    if r["target_s"] is not None:
        r["overrun_s"] = r["train_s"] - r["target_s"]
        assert 0 <= r["overrun_s"] < 3
    elif not small:
        assert r["steps"] == 1500 and r["tokens"] == 12288000
    if not small:
        for t in LENGTHS:
            fixed = r["fixed"][str(t)]
            assert len(fixed["span_ce"]) == 80
            assert math.isclose(
                math.exp(sum(fixed["span_ce"]) / 80), fixed["ppl"], rel_tol=1e-12
            )


def audit_synthetic(rows):
    assert set(rows) == set(MODES)
    test = evaluation()
    held = set().union(*(fingerprints(x) for x, y in test.values()))
    assert len(held) == 8 * N
    for i in range(max(r["steps"] for r in rows.values())):
        assert fingerprints(generate("train", 256, i)[0]).isdisjoint(held)
    for name, r in rows.items():
        assert name == r["mode"] and r["seed"] == 42 and r["target_s"] == 60
        audit_record(r, True)
        for t, (x, y) in test.items():
            s = r["scores"][str(t)]
            assert s["truth"] == y.tolist() and s["per_task"] == N
            p = torch.tensor(s["predictions"])
            assert p.shape == y.shape and p.min() >= 0 and p.max() < 128
            for j, key in enumerate(("copy", "overwrite")):
                assert s[key] == int((p[j::2] == y[j::2]).sum())
                s[key + "_accuracy"] = s[key] / N
                rec = x[j::2, :-4].reshape(N, -1, 4)
                match = rec[:, :, 2] == x[j::2, -1:]
                last = (match * torch.arange(rec.shape[1])).amax(1)
                assert torch.equal(rec[torch.arange(N), last, 3], y[j::2])
                gaps = t - 1 - (4 * last + 3)
                s[key + "_by_value_distance"] = {}
                for lo, hi in [
                    (0, 128),
                    (128, 256),
                    (256, 384),
                    (384, 512),
                    (512, 1024),
                    (1024, 2048),
                ]:
                    mask = (gaps > lo) & (gaps <= hi)
                    if mask.any():
                        s[key + "_by_value_distance"][f"{lo + 1}-{hi}"] = [
                            int(((p[j::2] == y[j::2]) & mask).sum()),
                            int(mask.sum()),
                        ]
            writes = x[1::2, :-4].reshape(N, -1, 4)
            values = writes[:, :, 3][writes[:, :, 2] == x[1::2, -1:]].view(N, 4)
            assert torch.equal(values[:, -1], y[1::2])
            s["stale_overwrite_answers"] = int(
                (values[:, :3] == p[1::2, None]).any(-1).sum()
            )


def collect():
    path = OUT / "main.json"
    out = json.loads(path.read_text())
    assert "T4" in out["env"]["gpu"]
    ref = json.loads(Path("results/r9_cirno_spin_d1/metrics.json").read_text())
    assert out["data"] == ref["c"]["data"] == ref["extra"]["data"]
    starts = torch.randint(
        0,
        out["data"]["train"] - 257,
        (8000, 32),
        generator=torch.Generator().manual_seed(12345),
    )
    assert digest(starts) == out["extended_sha256"]
    assert digest(starts[:1500]) == out["data"]["sha256"]["starts"]
    a = out["wiki"]
    best = min((LINEAR, MLP), key=lambda m: a[m + "_42"]["fixed"]["2048"]["ppl"])
    assert out["best_ttt"] == best
    target = max(a[m + "_42"]["train_s"] for m in (LINEAR, MLP))
    assert out["target_s"] == target
    timed = {
        m: m + ("_time" if a[m + "_42"]["train_s"] < target else "_42") for m in MODES
    }
    assert set(a) == {m + "_42" for m in MODES} | {
        m + "_43" for m in (best, DECAY, TIER)
    } | set(timed.values())
    for name, r in a.items():
        assert name == r["mode"] + "_" + ("time" if r["target_s"] else str(r["seed"]))
        if r["target_s"]:
            assert r["target_s"] == target and r["seed"] == 42
            if r["schedule"] == "resume_floor":
                assert r["train_ce"][:1500] == a[r["mode"] + "_42"]["train_ce"]
        audit_record(r, False)
    out["time_rows"] = timed
    out["paired_2048"] = {}
    for suffix in ("_42", "_43", "_time"):
        names = (
            timed
            if suffix == "_time"
            else {m: m + suffix for m in MODES if m + suffix in a}
        )
        for m in (LINEAR, MLP):
            if m in names:
                for ctrl in (DECAY, TIER):
                    out["paired_2048"][names[m] + " minus " + names[ctrl]] = paired(
                        a[names[m]], a[names[ctrl]]
                    )
    audit_synthetic(out["synthetic"])
    usage = [
        json.loads(line) for line in (OUT / "usage.jsonl").read_text().splitlines()
    ]
    assert usage[-1]["hourly"] == 0 and "Active assignments: 0" in usage[-1]["raw"]
    released = next(s for s in usage if s["label"] == "released")
    duration = (
        datetime.fromisoformat(released["utc"])
        - datetime.fromisoformat(usage[0]["utc"])
    ).total_seconds()
    cost = round(usage[0]["balance"] - usage[-1]["balance"], 2)
    out["billing"] = {
        "snapshots": usage,
        "elapsed_s": duration,
        "balance_delta_cu": cost,
        "elapsed_rate_cu": duration * usage[1]["hourly"] / 3600,
    }
    assert max(cost, out["billing"]["elapsed_rate_cu"]) <= 2
    out["raw_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    out["config"] = {
        "data_seed": 12345,
        "batch": 32,
        "context": 256,
        "layers": [6, 4],
        "width": [384, 192],
        "heads": 6,
        "optimizer": "AdamW",
        "betas": [0.9, 0.95],
        "lr": 0.0006,
        "hash_lr": 0.0018,
        "weight_decay": 0.1,
        "hash_weight_decay": 0,
        "clip": 1,
        "warmup_wiki": 100,
        "warmup_synthetic": 50,
        "chunk": 16,
        "ttt_read": "previous chunk state",
        "synthetic_seed": 911,
        "selection": "minimum seed-42 fixed-step validation PPL at 2048 among TTT models",
    }
    (OUT / "metrics.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    for name, r in a.items():
        print(
            name,
            r["steps"],
            r["train_s"],
            r["tok_s"],
            r["schedule"],
            r["skipped"],
            [v["ppl"] for v in r["fixed"].values()],
        )
    for name, r in out["synthetic"].items():
        print(
            name,
            r["steps"],
            r["train_s"],
            r["skipped"],
            [
                [v[k] for v in r["scores"].values()]
                for k in ("copy", "overwrite", "stale_overwrite_answers")
            ],
        )
    print(out["billing"], out["paired_2048"])
    return out


if __name__ == "__main__":
    collect()
