"""
Gemma 4 E2B Direct-Audio + Vision Zero-CoT Tool Router (Apple Silicon MLX 4-bit via mlx-vlm).

Supports:
  - Text queries AND direct spoken `.wav` audio-in (no separate STT stage!)
  - Native Google Gemma 4 `<|tool_call>call:name{...}<tool_call|>` parsing
  - Free mode-aware peak-entropy (`max_entropy`) escalation to Neutrino-2 or cloud APIs
"""

import argparse
import json
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx_vlm
import numpy as np
from mlx_vlm.generate import stream_generate

from gemma4_utils import parse_gemma4_tool_calls, prepare_gemma4_messages


def _mx_cross3(a: mx.array, b: mx.array) -> mx.array:
    """Exact 3D cross product along last axis in pure MLX (Apple Metal)."""
    ax, ay, az = a[..., 0:1], a[..., 1:2], a[..., 2:3]
    bx, by, bz = b[..., 0:1], b[..., 1:2], b[..., 2:3]
    return mx.concatenate([ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx], axis=-1)


def _mx_cayley_mobius_llg(s: mx.array, B: mx.array, omega_raw: mx.array, gamma_raw: mx.array) -> mx.array:
    c_w = 0.5 * nn.softplus(omega_raw).reshape(1, -1, 1)
    gam = 0.8 * mx.sigmoid(gamma_raw).reshape(1, -1, 1)
    b2 = mx.sum(B * B, axis=-1, keepdims=True)
    r = (c_w / mx.sqrt(1.0 + (c_w * c_w) * b2 / (1.25 * 1.25))) * B
    r2 = mx.sum(r * r, axis=-1, keepdims=True)
    r_x_s = _mx_cross3(r, s)
    s_rot = s + (2.0 / (1.0 + r2)) * (r_x_s + _mx_cross3(r, r_x_s))

    p = (0.5 * gam / mx.sqrt(1.0 + b2)) * B
    p2 = mx.sum(p * p, axis=-1, keepdims=True)
    p0 = 1.0 + 0.25 * p2
    p_dot_s = mx.sum(p * s_rot, axis=-1, keepdims=True)
    num = (p0 * p0 - p2) * s_rot + 2.0 * (p_dot_s + p0) * p
    den = mx.maximum((p0 * p0 + p2) + 2.0 * p0 * p_dot_s, 1e-6)
    return num / den


class MLXSpinorLoopGraft:
    """Pure MLX (Apple Metal) mirror of Gemma4SpinorLoopGraft loaded from `.npz`."""

    def __init__(self, npz_path: str, n_ticks: int = 6, halt_eps: float | None = None):
        w = np.load(npz_path)
        self.in_norm_w = mx.array(w["in_norm.weight"])
        self.to_s0_w = mx.array(w["to_s0.weight"])
        self.to_cond_w = mx.array(w["to_cond.weight"])
        self.dm_a = mx.array(w["dm_a"])
        self.dm_b = mx.array(w["dm_b"])
        self.dm_n = mx.array(w["dm_n"])
        self.dm_w = mx.array(w["dm_w"])
        self.slot_bias = mx.array(w["slot_bias"])
        self.attn_scale = mx.array(w["attn_scale"])
        self.rx_in_w = mx.array(w["rx_in.weight"])
        self.rx_in_b = mx.array(w["rx_in.bias"])
        self.rx_out_w = mx.array(w["rx_out.weight"])
        self.rx_out_b = mx.array(w["rx_out.bias"])
        self.omega_a = mx.array(w["omega_a"])
        self.gamma_a = mx.array(w["gamma_a"])
        self.omega_m = mx.array(w["omega_m"])
        self.gamma_m = mx.array(w["gamma_m"])
        self.out_proj_w = mx.array(w["out_proj.weight"])
        self.gate_alpha = mx.array(w["gate_alpha"])
        self.D_s = int(self.to_s0_w.shape[0])
        self.H = self.D_s // 3
        self.n_ticks = n_ticks
        self.halt_eps = halt_eps
        self.last_halt_steps: list[float] = []

    def _one_tick(self, s: mx.array, cond: mx.array) -> mx.array:
        N = s.shape[0]
        n_u = self.dm_n / mx.maximum(mx.sqrt(mx.sum(self.dm_n * self.dm_n)), 1e-6)
        n_u3 = n_u.reshape(1, 1, 3)
        w3 = mx.broadcast_to(self.dm_w.reshape(1, 1, 3), s.shape)
        ms = self.dm_a * s + self.dm_b * mx.sum(s * n_u3, axis=-1, keepdims=True) * n_u3 + _mx_cross3(w3, s)
        logits = self.attn_scale * mx.matmul(s, mx.swapaxes(ms, 1, 2)) + self.slot_bias[None, :, :]
        attn_w = mx.softmax(logits, axis=-1)
        B_attn = mx.matmul(attn_w, s)
        s_mid = _mx_cayley_mobius_llg(s, B_attn, self.omega_a, self.gamma_a)

        rx_inp = mx.concatenate([s_mid.reshape(N, self.D_s), cond], axis=-1)
        h_rx = nn.silu(rx_inp @ self.rx_in_w.T + self.rx_in_b)
        B_rx = (h_rx @ self.rx_out_w.T + self.rx_out_b).reshape(N, self.H, 3)
        return _mx_cayley_mobius_llg(s_mid, B_rx, self.omega_m, self.gamma_m)

    def __call__(self, h: mx.array) -> mx.array:
        orig_dtype = h.dtype
        B, T, D = h.shape
        hf = h.astype(mx.float32)
        rms = mx.sqrt(mx.mean(hf * hf, axis=-1, keepdims=True) + 1e-6)
        h_n = (hf / rms) * self.in_norm_w
        s0_raw = (h_n @ self.to_s0_w.T).reshape(B * T, self.H, 3)
        s0 = s0_raw / mx.maximum(mx.sqrt(mx.sum(s0_raw * s0_raw, axis=-1, keepdims=True)), 1e-6)
        cond = (h_n @ self.to_cond_w.T).reshape(B * T, self.D_s)

        s = s0
        if self.halt_eps is None:
            for _ in range(self.n_ticks):
                s = self._one_tick(s, cond)
        else:
            steps_taken = 0
            for k in range(1, self.n_ticks + 1):
                s_new = self._one_tick(s, cond)
                v = float(mx.mean(mx.sqrt(mx.sum((s_new - s) ** 2, axis=-1))).item())
                s = s_new
                steps_taken = k
                if v < self.halt_eps:
                    break
            self.last_halt_steps.append(float(steps_taken))

        delta = (s - s0).reshape(B, T, self.D_s)
        out = hf + self.gate_alpha * (delta @ self.out_proj_w.T)
        return out.astype(orig_dtype)


class _MLXLayerWithSpinorGraft(nn.Module):
    def __init__(self, layer, graft: MLXSpinorLoopGraft):
        super().__init__()
        self["layer"] = layer
        object.__setattr__(self, "_graft", graft)

    def __call__(self, *args, **kwargs):
        res = self["layer"](*args, **kwargs)
        graft = object.__getattribute__(self, "_graft")
        if isinstance(res, tuple):
            return (graft(res[0]),) + res[1:]
        return graft(res)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if "layer" in self:
                return getattr(self["layer"], name)
            raise


@dataclass
class Gemma4RouteResult:
    tool_calls: list[dict]
    text: str
    mean_entropy: float
    max_entropy: float
    first_tok_entropy: float
    min_prob: float
    escalated: bool
    backend: str
    ttft_ms: float
    total_ms: float
    n_tokens: int
    audio_input: bool


class Gemma4ToolRouter:
    """Native direct-audio + text Zero-CoT Gemma 4 E2B tool router on Apple Metal (mlx-vlm)."""

    def __init__(
        self,
        model_path: str,
        tool_max_entropy_threshold: float = 0.85,
        abstain_first_tok_entropy_threshold: float = 0.70,
        escalate_base_url: str | None = None,
        escalate_model: str = "neutrino-2",
        escalate_api_key: str = "fermion-local",
        escalate_effort: str = "low",
    ):
        self.model_path = str(model_path)
        self.tool_max_entropy_threshold = tool_max_entropy_threshold
        self.abstain_first_tok_entropy_threshold = abstain_first_tok_entropy_threshold
        self.escalate_base_url = escalate_base_url
        self.escalate_model = escalate_model
        self.escalate_api_key = escalate_api_key
        self.escalate_effort = escalate_effort

        self.model, self.processor = mlx_vlm.load(self.model_path)
        self.s2_graft = None
        graft_npz = Path(self.model_path) / "gemma4_s2_graft.npz"
        if graft_npz.exists():
            self.s2_graft = MLXSpinorLoopGraft(str(graft_npz))
            layers = self.model.language_model.model.layers
            layers[19] = _MLXLayerWithSpinorGraft(layers[19], self.s2_graft)
            print(f"[S2] Attached native MLX Mars-v4 S^2 Cayley-Mobius graft after layer 19 (alpha={float(self.s2_graft.gate_alpha.item()):.4f})")
        self.tok = self.processor.tokenizer
        self.stop_ids = set()
        for t in ("<eos>", "<turn|>", "<|tool_response>"):
            tid = self.tok.convert_tokens_to_ids(t)
            if isinstance(tid, int) and tid >= 0:
                self.stop_ids.add(tid)
        if getattr(self.tok, "eos_token_id", None) is not None:
            self.stop_ids.add(self.tok.eos_token_id)

        self._client = None
        if self.escalate_base_url:
            from openai import OpenAI
            self._client = OpenAI(base_url=self.escalate_base_url, api_key=self.escalate_api_key)

    def _run_local(
        self,
        prompt: str,
        audio_path: str | None = None,
        image_path: str | None = None,
        max_tokens: int = 160,
    ) -> tuple[str, float, float, float, float, float, float, int]:
        t0 = time.perf_counter()
        ttft_ms = None
        gen_ids = []
        ents = []
        min_p = 1.0

        kwargs = dict(max_tokens=max_tokens, temperature=0.0)
        if audio_path:
            kwargs["audio"] = audio_path
        if image_path:
            kwargs["image"] = image_path

        for chunk in stream_generate(self.model, self.processor, prompt, **kwargs):
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1000.0
            tid = chunk.token
            if tid is None:
                continue
            if tid in self.stop_ids:
                break
            gen_ids.append(tid)
            lp = chunk.logprobs
            if lp is not None:
                lp_arr = lp if isinstance(lp, mx.array) else mx.array(lp)
                p = mx.exp(lp_arr)
                ent = float((-mx.sum(p * lp_arr)).item())
                pt = float(mx.exp(lp_arr[tid]).item()) if lp_arr.ndim == 1 else float(mx.max(p).item())
                ents.append(ent)
                min_p = min(min_p, pt)

        total_ms = (time.perf_counter() - t0) * 1000.0
        if ttft_ms is None:
            ttft_ms = total_ms
        text = self.tok.decode(gen_ids, skip_special_tokens=False).strip()
        mean_ent = sum(ents) / len(ents) if ents else 0.0
        max_ent = max(ents) if ents else 0.0
        first_ent = ents[0] if ents else 0.0
        return text, mean_ent, max_ent, first_ent, min_p, ttft_ms, total_ms, len(gen_ids)

    def route(
        self,
        messages: list[dict] | None,
        tools: list[dict],
        audio_path: str | None = None,
        image_path: str | None = None,
        max_tokens: int = 160,
        allow_escalation: bool = True,
    ) -> Gemma4RouteResult:
        if audio_path and not messages:
            # Direct spoken audio-in -> Gemma 4 native <|audio> slot!
            msgs = [{"role": "user", "content": [{"type": "audio"}]}]
        else:
            msgs = prepare_gemma4_messages(messages or [])

        prompt = self.tok.apply_chat_template(
            msgs, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        # Ensure audio placeholder token is present when audio_path is given
        if audio_path and "<|audio|>" not in prompt:
            prompt = prompt.replace("<|turn>user\n", "<|turn>user\n<|audio><|audio|><audio|>", 1)

        text, mean_ent, max_ent, first_ent, min_p, ttft_ms, total_ms, n_toks = self._run_local(
            prompt, audio_path=audio_path, image_path=image_path, max_tokens=max_tokens
        )
        calls = parse_gemma4_tool_calls(text)
        is_tool = "<|tool_call>" in text
        malformed = is_tool and (len(calls) == 0)
        uncertain = (max_ent > self.tool_max_entropy_threshold) if is_tool else (first_ent > self.abstain_first_tok_entropy_threshold)

        if allow_escalation and self._client is not None and (uncertain or malformed) and not audio_path:
            ts = time.perf_counter()
            resp = self._client.chat.completions.create(
                model=self.escalate_model,
                messages=messages,
                tools=tools,
                temperature=0.0,
                max_tokens=384,
                extra_body={"reasoning_effort": self.escalate_effort},
            )
            esc_ms = (time.perf_counter() - ts) * 1000.0
            msg = resp.choices[0].message
            esc_calls = []
            if getattr(msg, "tool_calls", None):
                for tc in msg.tool_calls:
                    try:
                        args = json.loads(tc.function.arguments) if isinstance(tc.function.arguments, str) else tc.function.arguments
                    except Exception:
                        args = {}
                    esc_calls.append({"name": tc.function.name, "arguments": args})
            return Gemma4RouteResult(
                tool_calls=esc_calls,
                text=(msg.content or "").strip(),
                mean_entropy=round(mean_ent, 4),
                max_entropy=round(max_ent, 4),
                first_tok_entropy=round(first_ent, 4),
                min_prob=round(min_p, 4),
                escalated=True,
                backend=self.escalate_model,
                ttft_ms=round(ttft_ms, 1),
                total_ms=round(total_ms + esc_ms, 1),
                n_tokens=n_toks,
                audio_input=bool(audio_path),
            )

        return Gemma4RouteResult(
            tool_calls=calls,
            text=text,
            mean_entropy=round(mean_ent, 4),
            max_entropy=round(max_ent, 4),
            first_tok_entropy=round(first_ent, 4),
            min_prob=round(min_p, 4),
            escalated=False,
            backend="gemma4_e2b_mlx_4bit",
            ttft_ms=round(ttft_ms, 1),
            total_ms=round(total_ms, 1),
            n_tokens=n_toks,
            audio_input=bool(audio_path),
        )


def main():
    ap = argparse.ArgumentParser(description="Gemma 4 E2B Direct-Audio + Text MLX 4-Bit Tool Router")
    ap.add_argument("--model", default=str(Path(__file__).parent / "ft_mlx_4bit"))
    ap.add_argument("--query", default=None)
    ap.add_argument("--audio", default=None, help="Path to 16kHz WAV file for direct audio-in!")
    ap.add_argument("--tools-json", required=True)
    ap.add_argument("--threshold", type=float, default=0.85)
    ap.add_argument("--escalate-url", default=None)
    args = ap.parse_args()

    with open(args.tools_json) as f:
        tools = json.load(f)
    r = Gemma4ToolRouter(args.model, tool_max_entropy_threshold=args.threshold, escalate_base_url=args.escalate_url)
    msgs = [{"role": "user", "content": args.query}] if args.query else None
    res = r.route(msgs, tools, audio_path=args.audio)
    print(json.dumps(asdict(res), indent=2))


if __name__ == "__main__":
    main()
