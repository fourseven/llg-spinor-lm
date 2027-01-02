"""Colab T4 driver for Qwen3-0.6B Euclidean Looped-Graft Control. Run from repo root."""

import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path

CLI = os.getenv("COLAB") or shutil.which("colab") or os.path.expanduser("~/.local/bin/colab")
SESSION = f"graftctrl-{os.getpid()}"
OUT = Path("results/r12b_qwen_euclidean_graft_control")
FILES = [
    "experiments/__init__.py",
    "tiny_tool_router/__init__.py",
    "tiny_tool_router/build_dataset_and_baseline.py",
    "tiny_tool_router/train_student_arms.py",
    "tiny_tool_router/results/eval_tool_400.jsonl",
    "tiny_tool_router/results/local_agent_suite_40.jsonl",
    "experiments/r12b_qwen_euclidean_graft_control/__init__.py",
    "experiments/r12b_qwen_euclidean_graft_control/graft.py",
    "experiments/r12b_qwen_euclidean_graft_control/test_graft.py",
    "experiments/r12b_qwen_euclidean_graft_control/run.py",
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


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    for f in FILES:
        if not Path(f).exists():
            if f.endswith("__init__.py"):
                Path(f).write_text("")
            else:
                raise FileNotFoundError(f)
    with tempfile.TemporaryDirectory(dir=OUT) as folder:
        tmp = Path(folder)
        with tarfile.open(tmp / "src.tgz", "w:gz") as tar:
            for path in FILES:
                tar.add(path)
        if snapshot("before")["hourly"] != 0:
            raise RuntimeError("Another assignment is billing")
        try:
            cli("new", "-s", SESSION, "--gpu", "T4")
            rate = snapshot("allocated")["hourly"]
            if not 0 < rate <= 1.8:
                raise RuntimeError(f"Unexpected T4 usage rate: {rate}")
            cli("upload", "-s", SESSION, tmp / "src.tgz", "/content/src.tgz")
            source = tmp / "remote.py"
            source.write_text("""
import subprocess, sys
subprocess.check_call(["tar", "xzf", "/content/src.tgz", "-C", "/content"])
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "peft", "datasets"])
subprocess.check_call([sys.executable, "-m", "pytest", "-q", "experiments/r12b_qwen_euclidean_graft_control/test_graft.py"], cwd="/content")
cmd = [sys.executable, "-u", "-m", "experiments.r12b_qwen_euclidean_graft_control.run"]
with subprocess.Popen(cmd, cwd="/content", stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT, text=True) as job:
    for line in job.stdout:
        print(line, end="", flush=True)
    if job.wait():
        raise RuntimeError(f"R12b exited with {job.returncode}")
""")
            try:
                cli("exec", "-s", SESSION, "--timeout", "4800", "--file", source, timeout=5000)
            finally:
                if Path("/tmp").exists():
                    try:
                        cli("download", "-s", SESSION, "/content/main.json", tmp / "main.json")
                        (tmp / "main.json").replace(OUT / "main.json")
                    except Exception as exc:
                        print("Download warning:", exc, flush=True)
            snapshot("after_main")
        finally:
            try:
                cli("stop", "-s", SESSION)
            except subprocess.CalledProcessError:
                cli("stop", "-s", SESSION)
            snapshot("released")
            listing = subprocess.run([CLI, "ls"], check=False, capture_output=True, text=True)
            print(listing.stdout, listing.stderr, flush=True)


if __name__ == "__main__":
    main()
