"""
SpinorOptMem Companion Server — Local Apple Silicon Metal Server running our
fine-tuned Gemma 4 E2B + Mars-v4 S^2 Cayley-Mobius D'Alembert Graft (`ft_s2_mlx_4bit`).

Exposes:
  GET  /health         -> Model, S^2 graft status, alpha, default halt_eps
  POST /v1/agent/turn  -> Accepts messages, tools, optional base64 16kHz WAV audio_b64,
                          halt_eps, entropy_threshold; returns tool_calls, text,
                          S^2 adaptive tick count, max_entropy, escalation telemetry.

Launch:
  /Users/mathew/Development/llg-spinor-lm/tiny_tool_router/.venv/bin/python gemma4_s2_server.py --port 8090
"""

import argparse
import asyncio
import base64
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

GEMMA4_DIR = Path("/Users/mathew/Development/llg-spinor-lm/gemma4_agent")
sys.path.insert(0, str(GEMMA4_DIR))

from gemma4_router import Gemma4ToolRouter

app = FastAPI(title="SpinorOptMem S^2 Companion Server", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_ROUTER: Gemma4ToolRouter | None = None
_LOCK: asyncio.Lock | None = None
_DEFAULT_MODEL = str(GEMMA4_DIR / "ft_s2_mlx_4bit")


def _get_lock() -> asyncio.Lock:
    global _LOCK
    if _LOCK is None:
        _LOCK = asyncio.Lock()
    return _LOCK


class AgentTurnRequest(BaseModel):
    messages: list[dict[str, Any]] = Field(default_factory=list)
    tools: list[dict[str, Any]] = Field(default_factory=list)
    audio_b64: str | None = None
    max_tokens: int = 256
    halt_eps: float | None = 0.08
    entropy_threshold: float = 0.85
    allow_escalation: bool = True


@app.get("/health")
async def health():
    if _ROUTER is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    has_s2 = _ROUTER.s2_graft is not None
    alpha = round(float(_ROUTER.s2_graft.gate_alpha.item()), 5) if has_s2 else 0.0
    return {
        "status": "ok",
        "model": Path(_ROUTER.model_path).name,
        "s2_graft_active": has_s2,
        "s2_layer": 19 if has_s2 else None,
        "s2_alpha": alpha,
        "s2_max_ticks": _ROUTER.s2_graft.n_ticks if has_s2 else 0,
        "escalate_model": _ROUTER.escalate_model if _ROUTER._client else None,
    }


@app.post("/v1/agent/turn")
async def agent_turn(req: AgentTurnRequest):
    if _ROUTER is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    tmp_wav = None
    try:
        if req.audio_b64:
            wav_bytes = base64.b64decode(req.audio_b64)
            fd, tmp_wav = tempfile.mkstemp(suffix=".wav", prefix="spinor_audio_")
            with os.fdopen(fd, "wb") as f:
                f.write(wav_bytes)

        async with _get_lock():
            _ROUTER.tool_max_entropy_threshold = req.entropy_threshold
            if _ROUTER.s2_graft is not None:
                _ROUTER.s2_graft.halt_eps = req.halt_eps if (req.halt_eps and req.halt_eps > 0) else None
                _ROUTER.s2_graft.last_halt_steps = []

            # If audio_b64 is provided alongside prior history, place a clean audio user turn
            msgs = list(req.messages)
            if tmp_wav is not None:
                if not msgs or msgs[-1].get("role") != "user":
                    msgs.append({"role": "user", "content": [{"type": "audio"}]})
                else:
                    last_c = msgs[-1].get("content")
                    if isinstance(last_c, str) and (not last_c.strip() or last_c.strip() == "(spoken audio command)"):
                        msgs[-1] = {"role": "user", "content": [{"type": "audio"}]}
                    elif isinstance(last_c, str):
                        msgs[-1] = {"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": last_c}]}

            res = _ROUTER.route(
                messages=msgs if msgs else None,
                tools=req.tools,
                audio_path=tmp_wav,
                max_tokens=req.max_tokens,
                allow_escalation=req.allow_escalation,
            )

            s2_avg_steps = None
            if _ROUTER.s2_graft is not None:
                hist = _ROUTER.s2_graft.last_halt_steps
                s2_avg_steps = round(float(np.mean(hist)), 2) if hist else float(_ROUTER.s2_graft.n_ticks)

        return {
            "tool_calls": res.tool_calls,
            "text": res.text,
            "mean_entropy": res.mean_entropy,
            "max_entropy": res.max_entropy,
            "first_tok_entropy": res.first_tok_entropy,
            "min_prob": res.min_prob,
            "s2_avg_steps": s2_avg_steps,
            "s2_max_ticks": _ROUTER.s2_graft.n_ticks if _ROUTER.s2_graft else 0,
            "escalated": res.escalated,
            "backend": res.backend,
            "ttft_ms": res.ttft_ms,
            "total_ms": res.total_ms,
            "n_tokens": res.n_tokens,
            "audio_input": res.audio_input,
        }
    finally:
        if tmp_wav and os.path.exists(tmp_wav):
            try:
                os.unlink(tmp_wav)
            except OSError:
                pass


def main():
    global _ROUTER
    ap = argparse.ArgumentParser(description="SpinorOptMem Gemma 4 E2B + S^2 Graft Companion Server")
    ap.add_argument("--model", default=_DEFAULT_MODEL)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--escalate-url", default=None, help="Optional e.g. http://127.0.0.1:8000/v1 (Neutrino-2)")
    ap.add_argument("--escalate-model", default="neutrino-2")
    args = ap.parse_args()

    print(f"Loading Gemma 4 E2B + S^2 Graft from {args.model}...")
    _ROUTER = Gemma4ToolRouter(
        model_path=args.model,
        escalate_base_url=args.escalate_url,
        escalate_model=args.escalate_model,
    )
    print(f"SpinorOptMem server ready on http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
