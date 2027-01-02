"""Round 10 controls. Keep Round 9's trainer, batching and scoring intact."""

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import nn

from experiments import r8_controlled_ablation as r8
from experiments.r9_cirno_spin_d1 import language as r9
from experiments.r9_cirno_spin_d1.language import BS, D, H, T
from llg_spinor.spin_d1 import mobius_step

# Fixed before training from the seed-42 clocks 1500 * 586.66 / 347.74.
LONG_STEPS = 2530
JOBS = {
    "main": [
        ("decay_time", 42),
        ("post_decay", 42),
        ("post_decay", 43),
        ("spin_static", 42),
        ("spin_static", 43),
    ],
    "bonus": [("spin_compiled", 42)],
}


class PostDecay(r9.Shared):
    """R9 post block with the R8 Llama per-head causal log bias per visit."""

    def __init__(self):
        super().__init__("post")
        self.raw = nn.Parameter(torch.linspace(-5.5, 0.0, H).repeat(2, 1))

    def forward(self, x, anchor, cos, sin, loop):
        b, t, _ = x.shape
        q, k, v = [
            a.view(b, t, H, -1).transpose(1, 2) for a in self.qkv(x).chunk(3, -1)
        ]
        pos = torch.arange(t, device=x.device, dtype=torch.float32)
        lag = pos[:, None] - pos[None, :]
        rates = F.softplus(self.raw[loop]).view(1, H, 1, 1)
        bias = (-rates * lag.clamp_min(0)).masked_fill(lag < 0, -torch.inf)
        a = F.scaled_dot_product_attention(
            r8.apply_standard_rope(q, cos, sin),
            r8.apply_standard_rope(k, cos, sin),
            v,
            attn_mask=bias.to(q.dtype),
        )
        g1, g2 = self.gain[loop]
        x = F.rms_norm(
            x + self.proj(a.transpose(1, 2).reshape(b, t, D)), (D,), g1, eps=1e-6
        )
        return F.rms_norm(x + self.mlp(x), (D,), g2, eps=1e-6)


class Uncapped(r9.Shared):
    """Keep R9's attention switches independent of the cap."""

    def __init__(self, compiled_step=None):
        super().__init__("no_select" if compiled_step is None else "no_cap")
        self.compiled_step = compiled_step

    def update(self, x, h, anchor):
        step = (
            self.compiled_step if self.training and self.compiled_step else mobius_step
        )
        return step(x, h.float() * r9.CONFIG["spin_field_scale"])


class LoopControl(r9.Looped):
    def __init__(self, vocab, mode):
        # Match the R9 RNG stream, including the original six discarded blocks.
        r8.Round8LM.__init__(self, vocab, 2048, D, H, 6, arch="llama", use_decay=True)
        if mode == "post_decay":
            self.mode = "post"
            self.blocks = nn.ModuleList(PostDecay() for _ in range(3))
        elif mode in ("spin_static", "spin_compiled"):
            self.mode = "no_cap"
            step = (
                torch.compile(mobius_step, fullgraph=True)
                if mode == "spin_compiled"
                else None
            )
            self.blocks = nn.ModuleList(Uncapped(step) for _ in range(3))
        else:
            raise ValueError(mode)


def build(mode, vocab):
    if mode == "decay_time":
        return r8.Round8LM(vocab, 2048, D, H, 6, arch="llama", use_decay=True)
    return LoopControl(vocab, mode)


def digest(t):
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()


def extend(dataset):
    train, val, starts, val_ix, ends, vocab = dataset
    longer = torch.randint(
        0,
        len(train) - T - 1,
        (LONG_STEPS, BS),
        generator=torch.Generator().manual_seed(r9.CONFIG["data_seed"]),
    )
    assert torch.equal(longer[: r9.STEPS], starts)
    return train, val, longer, val_ix, ends, vocab


def parity(dataset, reference):
    train, val, _starts, _val_ix, ends, vocab = dataset
    info = {
        "train": len(train),
        "val": len(val),
        "vocab": vocab,
        "ends": ends.tolist(),
        "sha256": {
            k: digest(t) for k, t in zip(("train", "val", "starts", "val_ix"), dataset)
        },
    }
    for stage, seed in (("c", 42), ("extra", 43)):
        saved = reference[stage]
        assert info == saved["data"] and saved["config"] == r9.CONFIG
        for name in ("decay", "no_cap"):
            assert saved["models"][name]["seed"] == seed
    return info


def main():
    import triton

    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=JOBS)
    stage = parser.parse_args().stage
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    env = {
        "pytorch": torch.__version__,
        "device": "cuda",
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "triton": triton.__version__,
    }
    print(env, flush=True)
    assert "T4" in env["gpu"]
    ref_path = Path("results/r9_cirno_spin_d1/metrics.json")
    ref = json.loads(ref_path.read_text())
    data = r9.data()
    long_data = extend(data)
    out = {
        "env": env,
        "config": r9.CONFIG,
        "data": parity(data, ref),
        "extended_starts_sha256": digest(long_data[2]),
        "r9_sha256": hashlib.sha256(ref_path.read_bytes()).hexdigest(),
        "models": {},
    }
    print(
        "Round 9 token, batch, eval, seed and configuration checks passed", flush=True
    )
    path = Path(stage + ".json")
    for mode, seed in JOBS[stage]:
        gc.collect()
        torch.cuda.empty_cache()
        batches = long_data if mode == "decay_time" else data
        # Single-process scoped overrides keep R9 source and all trainer details unchanged.
        with (
            patch.object(r9, "build", build),
            patch.object(r9, "STEPS", len(batches[2])),
        ):
            r = r9.experiment("cuda", mode, seed, batches)
        assert r["params"] == 28_959_050
        r["peak_gib"] = r["peak_bytes"] / 2**30
        out["models"][f"{mode}_{seed}"] = r
        out["wall_s"] = time.monotonic() - start
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, allow_nan=False))
        tmp.replace(path)
    print("DONE", stage, out["wall_s"], flush=True)


if __name__ == "__main__":
    main()
