"""Run one stage at a time, preserving each completed model."""

import argparse
import json
import os
import time
from pathlib import Path

import torch

from experiments.r9_cirno_spin_d1 import depth, numerics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["ab", "c", "pilot", "extra"])
    parser.add_argument("--out", type=Path, default=Path("results/r9_cirno_spin_d1"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    start = time.monotonic()
    torch.set_num_threads(2)
    device = args.device
    info = {"pytorch": torch.__version__, "device": device, "cuda": torch.version.cuda}
    if device == "cuda":
        import triton

        info.update(gpu=torch.cuda.get_device_name(), triton=triton.__version__)
        torch.set_float32_matmul_precision("high")
    print(info, flush=True)
    out = args.out / (args.stage + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    results = {"env": info, "models": {}}

    def write():
        results["wall_s"] = time.monotonic() - start
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(results, allow_nan=False))
        os.replace(tmp, out)

    def save(name, r):
        results["models"][name] = r
        write()

    if args.stage == "ab" and out.exists():
        results = json.loads(out.read_text())
        assert results["env"] == info and results["config"] == depth.CONFIG
        start -= results["wall_s"]
        depth.run(device, save, completed=results["models"])
    elif args.stage == "ab":
        results["identities"] = numerics.identities("cpu" if device == "mps" else device)
        print({k: max(v) for k, v in results["identities"]["drift"].items()}, flush=True)
        write()
        if device == "cuda":
            results["benchmark"] = numerics.benchmark()
        results["config"] = depth.CONFIG
        write()
        depth.run(device, save)
    else:
        from experiments.r9_cirno_spin_d1 import language

        language.run(device, args.stage, results, save)
    write()
    print("DONE", args.stage, results["wall_s"], flush=True)


if __name__ == "__main__":
    main()
