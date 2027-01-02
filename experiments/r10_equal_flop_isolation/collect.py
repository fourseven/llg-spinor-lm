"""Validate raw Colab outputs and embed only the R9 runs used in the comparisons."""

import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

from experiments.r10_equal_flop_isolation.run import BS, JOBS, LONG_STEPS, D, T, r9

ROOT = Path("results/r10_equal_flop_isolation")
REFERENCE = ROOT.parent / "r9_cirno_spin_d1/metrics.json"
LENGTHS = [str(x) for x in r9.CONFIG["lengths"]]


def dense_cost(model, vocab):
    """Nominal fwd + bwd linear GEMM FLOPs. One MAC = two FLOPs each pass."""
    ff = 768 if model["mode"] in ("decay", "decay_time") else 1920
    blocks = 6 * (4 * D**2 + 3 * D * ff)
    # One tied output projection, hash_to_d, glial projection, two gates.
    shared = D * (vocab + 128 + D + 2)
    per_token = 6 * (blocks + shared)
    return {
        "block_linear_flops_per_token": 6 * blocks,
        "all_linear_flops_per_token": per_token,
        "train_linear_flops": per_token * model["tokens"],
    }


def audit(r, mode, seed):
    steps = LONG_STEPS if mode == "decay_time" else r9.STEPS
    assert r["mode"] == mode and r["seed"] == seed
    assert r["params"] == 28959050 and r["block_params"] == 5975460
    assert r["steps"] == len(r["train_ce"]) == len(r["grad_norm"]) == steps
    assert r["tokens"] == steps * BS * T
    assert [i for i, norm in enumerate(r["grad_norm"]) if norm is None] == r["skipped"]
    assert [v["step"] for v in r["validation"]] == [*range(0, steps, 500), steps]
    assert 0 < r["time_at_12_s"] < r["train_s"] < r["wall_s"]
    assert r["peak_gib"] == r["peak_bytes"] / 2**30 > 0
    assert list(r["fixed"]) == LENGTHS
    for v in r["fixed"].values():
        assert len(v["span_ce"]) == 80
        assert math.isclose(math.exp(fmean(v["span_ce"])), v["ppl"], rel_tol=1e-12)


def contrast(a, b):
    """A minus B, pairing identical windows. Lower CE is better."""
    result = {}
    for t in LENGTHS:
        x, y = a["fixed"][t], b["fixed"][t]
        diffs = [u - v for u, v in zip(x["span_ce"], y["span_ce"], strict=True)]
        # Sensitivity to dropping a single window, with both models paired.
        total = sum(diffs)
        result[t] = {
            "delta_ppl": x["ppl"] - y["ppl"],
            "delta_nats": fmean(diffs),
            "a_wins": sum(d < 0 for d in diffs),
            "ties": diffs.count(0.0),
            "a_wins_leave_one_out": sum(total - d < 0 for d in diffs),
        }
    return result


def collect():
    ref = json.loads(REFERENCE.read_text())
    fingerprint = hashlib.sha256(REFERENCE.read_bytes()).hexdigest()
    main = json.loads((ROOT / "main.json").read_text())
    results = {
        key: main[key]
        for key in ("config", "data", "env", "extended_starts_sha256", "r9_sha256")
    }
    assert main["r9_sha256"] == fingerprint and main["config"] == r9.CONFIG
    stages = {}
    models = {}
    for stage, jobs in JOBS.items():
        path = ROOT / (stage + ".json")
        if stage == "bonus" and not path.exists():
            continue
        raw = json.loads(path.read_text())
        assert all(raw[k] == v for k, v in results.items())
        assert set(raw["models"]) == {f"{mode}_{seed}" for mode, seed in jobs}
        stages[stage] = raw["wall_s"]
        for mode, seed in jobs:
            key = f"{mode}_{seed}"
            r = raw["models"][key]
            audit(r, mode, seed)
            models[key] = {**r, "source": f"r10/{stage}"}
    for stage, seed in (("c", 42), ("extra", 43)):
        assert all(ref[stage][k] == results[k] for k in ("config", "data", "env"))
        for mode in ("no_cap", "decay"):
            r = ref[stage]["models"][mode]
            r["peak_gib"] = r["peak_bytes"] / 2**30
            audit(r, mode, seed)
            models[f"{mode}_{seed}"] = {**r, "source": f"r9/{stage}"}
    for r in models.values():
        r.update(dense_cost(r, results["data"]["vocab"]))

    comparisons = {}
    for seed in (42, 43):
        pairs = [
            ("no_cap", "post_decay"),
            ("no_cap", "spin_static"),
            ("spin_static", "post_decay"),
            ("post_decay", "decay"),
            ("no_cap", "decay"),
        ]
        if seed == 42:
            pairs.append(("no_cap", "decay_time"))
            if "bonus" in stages:
                pairs.append(("spin_compiled", "no_cap"))
        for a, b in pairs:
            x, y = models[f"{a}_{seed}"], models[f"{b}_{seed}"]
            comparisons[f"{a}_minus_{b}_{seed}"] = contrast(x, y)
    llama, spin = models["decay_time_42"], models["no_cap_42"]
    prefix = 0
    for a, b in zip(llama["train_ce"], models["decay_42"]["train_ce"]):
        if a != b:
            break
        prefix += 1
    usage = [
        json.loads(line) for line in (ROOT / "usage.jsonl").read_text().splitlines()
    ]
    assert usage[0]["label"] == "before" and usage[-1]["label"] == "released"
    assert "Active assignments: 0" in usage[-1]["raw"]
    results.update(
        models=models,
        paired=comparisons,
        protocol={
            "reference": str(REFERENCE),
            "parity": "R9 c and extra data hashes, endpoints, config, seeds and environment checked. Extended starts verified to have the same 1500-batch prefix.",
            "time_control_steps": LONG_STEPS,
            "time_control_over_spin_42": llama["train_s"] / spin["train_s"],
            "same_initial_train_ce_steps_llama_42": prefix,
            "schedule": "R9 cosine over each run's own step count. 100-step warmup.",
            "clock": "train_s includes scheduled validation and cold training JIT. wall_s adds fixed targets and 35 validation batches. Both exclude model setup.",
            "precision": "FP16 autocast and GradScaler, FP32 state. Null gradient norms denote skipped steps.",
            "dense_cost": "6 FLOPs per applied linear weight per token including LM head and memory projections. Excludes attention products, glial mixing, lookup/copy, elementwise operations, optimizer and validation.",
        },
        accounting={
            "snapshots": usage,
            "balance_delta": round(usage[0]["balance"] - usage[-1]["balance"], 2),
            "stage_seconds": stages,
            "note": "Rounded account balances, not itemized billing. R9 costs excluded.",
        },
    )
    return results


if __name__ == "__main__":
    (ROOT / "metrics.json").write_text(
        json.dumps(collect(), indent=2, allow_nan=False) + "\n"
    )
