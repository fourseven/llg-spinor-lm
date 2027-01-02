"""Audit completed stages, then write a single reproducible metrics artifact."""

import argparse
import json
import math
from pathlib import Path

ROOT = Path("results/r9_cirno_spin_d1")


def load(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def audit(raw):
    ab = raw["ab"]
    assert set(ab["models"]) == {
        prefix + "_" + m for prefix in ("loop", "deep") for m in ("post", "spin", "cap", "llg")
    }
    for name, values in ab["identities"]["drift"].items():
        assert len(values) == 100
        assert max(values) < (1e-13 if "float64" in name else 1e-5)
    for m in ab["models"].values():
        assert len(m["train_ce"]) == len(m["grad_norm"]) == 700
        assert all(len(a) == 17 for a in m["depth"].values())
        for v in m["validation"]:
            assert math.isclose(math.exp(v["ce"]), v["ppl"], rel_tol=1e-7)
    assert raw["extra"]["data"] == raw["c"]["data"]
    assert raw["extra"]["config"] == raw["c"]["config"]
    for stage, seed in [("c", 42), ("extra", 43)]:
        group = raw[stage]["models"]
        expected = {"decay", "full", "no_cap"}
        if seed == 42:
            expected.update(["post", "rope", "no_haar", "no_select"])
        assert set(group) == expected
        for name, r in group.items():
            assert r["seed"] == seed and r["mode"] == name
            assert (
                r["tokens"] == 12288000
                and r["steps"] == len(r["train_ce"]) == len(r["grad_norm"]) == 1500
            )
            assert r["params"] == (28959014 if name in ("post", "rope") else 28959050)
            assert [v["step"] for v in r["validation"]] == [0, 500, 1000, 1500]
            assert set(r["fixed"]) == {"256", "512", "1024", "2048"}
            for v in r["fixed"].values():
                assert len(v["span_ce"]) == 80
                assert math.isclose(math.exp(sum(v["span_ce"]) / 80), v["ppl"], rel_tol=1e-7)
            assert [i for i, g in enumerate(r["grad_norm"]) if g is None] == r["skipped"]
    return raw


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--balances",
        type=float,
        nargs=5,
        required=True,
        help="CLI balance before ab and after each of ab attempt, ab resume, c, extra",
    )
    args = parser.parse_args()
    raw = audit({stage: load(stage) for stage in ("ab", "c", "extra")})
    raw["accounting"] = {
        "cli_balances": args.balances,
        "balance_delta": round(args.balances[0] - args.balances[-1], 2),
        "retained_stage_s": sum(x["wall_s"] for x in raw.values()),
        "note": "Stage seconds exclude VM setup and work lost to a 600 s no-output timeout. CLI balances are rounded account snapshots.",
    }
    raw["protocol"] = {
        "amp": "CUDA FP16 GradScaler, FP32 state",
        "depth_validation": "FP32",
        "grad_norm": "pre-clip parameter L2, null for nonfinite AMP skips",
        "depth_grad": "L2 of d(mean CE)/d(state) on the 16-window validation probe",
        "depth_rank": "mean exp(entropy(normalized singular values)) on uncentered windows",
        "depth_cosine": "mean off-diagonal normalized token dot product",
        "depth_init": "learned token and absolute position embeddings, strong LLG gamma ±1.5, raw lambda .55",
        "spin": "Cayley and bounded boost, optional stereographic cap anchored to normalized input",
        "selective": "key score sqrt(H) times per-head sum of full-width normalized key",
        "tied": "9B single shared block x16. 9C three blocks x2, independent gains and rates per visit",
        "extra": "seed 43 reuses data seed 12345. no_cap added after seed 42",
    }
    (ROOT / "metrics.json").write_text(json.dumps(raw, indent=2, allow_nan=False) + "\n")
