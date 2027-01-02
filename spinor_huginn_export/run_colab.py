#!/usr/bin/env python3
"""Colab T4 driver for SpinorOptMem v2 (Qwen3-0.6B + R17 Huginn Euclidean Looped Graft + Mobile-Agent Mix).

Politely waits for any other Colab GPU session (e.g. R18/R19) to finish so we never trip
concurrent billing guards, then:
  1. Allocates dedicated T4 (`colab new -s <SESSION> --gpu T4`)
  2. Trains Qwen3-0.6B + Layer-13 Huginn Euclidean Looped Graft on 4,000 base + 2x mobile-agent mix
  3. Evaluates `mobile_eval_50`, `local_agent_suite_40`, and `eval_tool_400`
  4. Downloads `metrics.json` + `export_fp16.tgz`
  5. Guaranteed `colab stop` teardown + `colab usage` billing audit
  6. Converts `export_fp16/` -> 4-bit MLX (`qwen3-0.6b-huginn-4bit`) with `huginn_graft.safetensors`
     and `model_type = "qwen3_huginn"` + embedded chat_template.
"""

import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/Users/mathew/Development/llg-spinor-lm")
OUT_DIR = ROOT / "spinor_huginn_export" / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CLI = os.getenv("COLAB") or shutil.which("colab") or os.path.expanduser("~/.local/bin/colab")
SESSION = f"spinorhug-{os.getpid()}"


def cli(*args, check=True, **kwargs):
    print(f"$ {CLI} {' '.join(map(str, args))}", flush=True)
    return subprocess.run([CLI, *map(str, args)], check=check, text=True, **kwargs)


def usage_snapshot(label: str) -> dict:
    out = cli("usage", capture_output=True).stdout
    print(f"[USAGE:{label}] {out.strip()}", flush=True)
    m_bal = re.search(r"balance:\s*([\d.]+)", out)
    m_rate = re.search(r"rate:\s*([\d.]+)", out)
    row = {
        "label": label,
        "utc": datetime.now(timezone.utc).isoformat(),
        "balance": float(m_bal.group(1)) if m_bal else -1.0,
        "hourly": float(m_rate.group(1)) if m_rate else -1.0,
        "raw": out.strip(),
    }
    with (OUT_DIR / "usage.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")
    return row


def wait_for_colab_idle(poll_sec: int = 60, max_wait_sec: int = 7200):
    """Wait politely until no other Colab GPU session is actively billing (avoids colliding with R18/R19)."""
    start = time.monotonic()
    while True:
        snap = usage_snapshot("wait_check")
        ls_out = subprocess.run([CLI, "ls"], capture_output=True, text=True).stdout.strip()
        if snap["hourly"] == 0.0 and ("BUSY" not in ls_out and "RUNNING" not in ls_out and "gpu-" not in ls_out):
            print("[QUEUE] Colab GPU is idle — proceeding to allocate T4!", flush=True)
            return
        elapsed = int(time.monotonic() - start)
        if elapsed >= max_wait_sec:
            raise RuntimeError(f"Timed out waiting {max_wait_sec}s for prior Colab sessions to finish.")
        print(f"[QUEUE] Another Colab session active (rate={snap['hourly']}/hr, waited {elapsed}s). Sleeping {poll_sec}s...", flush=True)
        time.sleep(poll_sec)


def main():
    t0 = time.monotonic()
    wait_for_colab_idle(poll_sec=60, max_wait_sec=7200)

    with tempfile.TemporaryDirectory(dir=OUT_DIR) as td:
        tmp = Path(td)
        tgz = tmp / "src.tgz"
        with tarfile.open(tgz, "w:gz") as tf:
            for rel in [
                "spinor_huginn_export/graft.py",
                "spinor_huginn_export/mobile_agent_data.py",
                "spinor_huginn_export/train_and_export.py",
                "tiny_tool_router/build_dataset_and_baseline.py",
                "tiny_tool_router/train_student_arms.py",
                "tiny_tool_router/results/eval_tool_400.jsonl",
                "tiny_tool_router/results/local_agent_suite_40.jsonl",
            ]:
                p = ROOT / rel
                assert p.exists(), f"Missing required file: {p}"
                tf.add(p, arcname=rel)
            empty = tmp / "__init__.py"
            empty.write_text("")
            tf.add(empty, arcname="spinor_huginn_export/__init__.py")
            tf.add(empty, arcname="tiny_tool_router/__init__.py")

        try:
            cli("new", "-s", SESSION, "--gpu", "T4")
            rate = usage_snapshot("allocated")["hourly"]
            if not 0 < rate <= 2.0:
                raise RuntimeError(f"Unexpected T4 usage rate: {rate}")

            cli("upload", "-s", SESSION, tgz, "/content/src.tgz")

            remote = tmp / "remote.py"
            remote.write_text(
                "import os, subprocess, sys\n"
                "os.chdir('/content')\n"
                "subprocess.check_call(['tar', 'xzf', '/content/src.tgz'])\n"
                "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'peft', 'datasets', 'safetensors', 'accelerate'])\n"
                "env = dict(os.environ, PYTHONPATH='/content', PYTHONUNBUFFERED='1')\n"
                "with subprocess.Popen([sys.executable, '-u', '-m', 'spinor_huginn_export.train_and_export'], cwd='/content', env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as job:\n"
                "    for line in job.stdout:\n"
                "        print(line, end='', flush=True)\n"
                "    if job.wait():\n"
                "        raise RuntimeError(f'train_and_export exited {job.returncode}')\n"
                "subprocess.check_call(['tar', 'czf', '/content/export_fp16.tgz', '-C', '/content', 'export_fp16'])\n"
                "print('REMOTE_ARCHIVE_READY', flush=True)\n"
            )
            cli("exec", "-s", SESSION, "--timeout", "4800", "--file", remote, timeout=5000)
            cli("download", "-s", SESSION, "/content/metrics.json", OUT_DIR / "metrics.json")
            cli("download", "-s", SESSION, "/content/export_fp16.tgz", OUT_DIR / "export_fp16.tgz")
            usage_snapshot("after_download")
        finally:
            print(f"\n[TEARDOWN] Stopping Colab session {SESSION}...", flush=True)
            subprocess.run([CLI, "stop", "-s", SESSION], check=False)
            usage_snapshot("released")
            ls = subprocess.run([CLI, "ls"], capture_output=True, text=True)
            print(ls.stdout, ls.stderr, flush=True)

    # Extract FP16 export and quantize to 4-bit MLX locally on Mac
    fp16_dir = OUT_DIR / "export_fp16"
    if fp16_dir.exists():
        shutil.rmtree(fp16_dir)
    with tarfile.open(OUT_DIR / "export_fp16.tgz", "r:gz") as tf:
        tf.extractall(OUT_DIR)

    mlx_dir = OUT_DIR / "qwen3-0.6b-huginn-4bit"
    if mlx_dir.exists():
        shutil.rmtree(mlx_dir)

    subprocess.run(
        [
            "uv", "run", "--with", "mlx-lm", "python", "-m", "mlx_lm.convert",
            "--hf-path", str(fp16_dir),
            "--mlx-path", str(mlx_dir),
            "-q", "--q-bits", "4", "--q-group-size", "64",
        ],
        check=True,
    )

    shutil.copy2(fp16_dir / "huginn_graft.safetensors", mlx_dir / "huginn_graft.safetensors")
    shutil.copy2(fp16_dir / "parity_check.npz", mlx_dir / "parity_check.npz")

    cfg_path = mlx_dir / "config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["model_type"] = "qwen3_huginn"
    cfg["huginn_graft"] = {
        "layer_idx": 13,
        "n_heads": 48,
        "hidden_mlp": 256,
        "default_ticks": 6,
        "max_ticks": 12,
        "default_halt_eps": 0.08,
    }
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")

    tok_cfg_path = mlx_dir / "tokenizer_config.json"
    tok_cfg = json.loads(tok_cfg_path.read_text())
    jinja_path = mlx_dir / "chat_template.jinja"
    if jinja_path.exists():
        tok_cfg["chat_template"] = jinja_path.read_text()
    elif (ROOT / "tiny_tool_router" / "mlx_model_4bit" / "chat_template.jinja").exists():
        ct = (ROOT / "tiny_tool_router" / "mlx_model_4bit" / "chat_template.jinja").read_text()
        (mlx_dir / "chat_template.jinja").write_text(ct)
        tok_cfg["chat_template"] = ct
    tok_cfg_path.write_text(json.dumps(tok_cfg, indent=2) + "\n")

    (OUT_DIR / "export_fp16.tgz").unlink(missing_ok=True)
    print(f"\nALL DONE in {time.monotonic() - t0:.1f}s -> {mlx_dir}", flush=True)


if __name__ == "__main__":
    main()
