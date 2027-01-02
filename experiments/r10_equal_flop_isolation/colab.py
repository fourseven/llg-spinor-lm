"""Run from the repository root. Only the named VM is released by this driver."""

import json
import os
import re
import subprocess
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

CLI = os.getenv("COLAB", "/Users/mathew/.local/bin/colab")
SESSION = f"spin10-{os.getpid()}"
OUT = Path("results/r10_equal_flop_isolation")
FILES = [
    "llg_spinor/__init__.py",
    "llg_spinor/triton_su2.py",
    "llg_spinor/spin_d1.py",
    "experiments/r2_common.py",
    "experiments/r8_controlled_ablation.py",
    "experiments/r9_cirno_spin_d1/language.py",
    "experiments/r10_equal_flop_isolation/run.py",
    "results/r9_cirno_spin_d1/metrics.json",
]


def cli(*args, **kwargs):
    return subprocess.run([CLI, *args], check=True, text=True, **kwargs)


def snapshot(label):
    output = cli("usage", capture_output=True).stdout
    print(label, output, flush=True)
    row = {
        "label": label,
        "utc": datetime.now(timezone.utc).isoformat(),
        "raw": output,
        "balance": float(re.search(r"balance: ([\d.]+)", output)[1]),
        "hourly": float(re.search(r"rate: ([\d.]+)", output)[1]),
    }
    with (OUT / "usage.jsonl").open("a") as f:
        print(json.dumps(row), file=f)
    return row


def stage(tmp, name, timeout):
    source = tmp / "remote.py"
    source.write_text(f"""
import subprocess, sys
subprocess.check_call(["tar","xzf","/content/src.tgz","-C","/content"])
cmd = [sys.executable, "-u", "-m", "experiments.r10_equal_flop_isolation.run", "{name}"]
with subprocess.Popen(cmd, cwd="/content", stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT, text=True) as job:
    for line in job.stdout:
        print(line, end="", flush=True)
    if job.wait():
        raise RuntimeError(f"stage exited with {{job.returncode}}")
""")
    try:
        cli(
            "exec", "-s", SESSION, "--timeout", "500", "--file", source, timeout=timeout
        )
    finally:
        filename = name + ".json"
        cli("download", "-s", SESSION, "/content/" + filename, tmp / filename)
        (tmp / filename).replace(OUT / filename)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    if any((OUT / x).exists() for x in ("main.json", "bonus.json", "usage.jsonl")):
        raise FileExistsError("Archive previous raw files before starting a fresh run")
    with tempfile.TemporaryDirectory(dir=OUT) as folder:
        tmp = Path(folder)
        with tarfile.open(tmp / "src.tgz", "w:gz") as tar:
            for path in FILES:
                tar.add(path)
        before = snapshot("before")
        start = time.monotonic()
        try:
            cli("new", "-s", SESSION, "--gpu", "T4")
            rate = snapshot("allocated")["hourly"]
            if not 0 < rate <= 1.8:
                raise RuntimeError("Unexpected T4 usage rate")
            cli("upload", "-s", SESSION, tmp / "src.tgz", "/content/src.tgz")
            elapsed = time.monotonic() - start
            stage(tmp, "main", 1.74 * 3600 / rate - elapsed)
            current = snapshot("after_main")
            spent = max(
                before["balance"] - current["balance"],
                (time.monotonic() - start) * rate / 3600,
            )
            # Reserve 12 minutes for cold JIT, training, eval and cleanup.
            if spent + 720 * rate / 3600 < 1.5:
                stage(tmp, "bonus", (1.47 - spent) * 3600 / rate)
                snapshot("after_bonus")
        finally:
            try:
                cli("stop", "-s", SESSION)
            except subprocess.CalledProcessError:
                cli("stop", "-s", SESSION)
            snapshot("released")
            cli("sessions")


if __name__ == "__main__":
    main()
