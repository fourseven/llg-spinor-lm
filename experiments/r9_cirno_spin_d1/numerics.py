"""9A. Test the actual state update and benchmark matching FP32 shapes."""

import torch
import torch.nn.functional as F

from llg_spinor.spin_d1 import mobius_step
from llg_spinor.triton_su2 import triton_su2_spinor_step


def identities(device="cpu"):
    torch.manual_seed(42)
    curves = {}
    for dtype, tol in [(torch.float64, 1e-13), (torch.float32, 1e-5)]:
        for d in (3, 64, 256, 512):
            x = F.normalize(torch.randn(32, d, device=device, dtype=dtype), dim=-1)
            errors = []
            for _ in range(100):
                field = F.normalize(torch.randn_like(x), dim=-1)
                x = mobius_step(x, field, dt=0.1)
                errors.append((x.norm(dim=-1) - 1).abs().max().item())
            assert max(errors) < tol, (dtype, d, max(errors))
            curves[f"{dtype}_{d}"] = errors
    x = F.normalize(torch.randn(32, 3, dtype=torch.float64, device=device), dim=-1)
    h = torch.randn_like(x)
    dt = 1e-6

    def step(t):
        return mobius_step(x, h, dt=t, gamma=1.5, damping=0.7)

    tangent = 1.5 * torch.linalg.cross(h, x) - 0.7 * torch.linalg.cross(x, torch.linalg.cross(x, h))
    err = ((step(dt) - step(-dt)) / (2 * dt) - tangent).abs().max().item()
    assert err < 1e-8
    return {
        "seed": 42,
        "trajectories": 32,
        "dt": 0.1,
        "steps": 100,
        "field": "iid unit Gaussian directions",
        "drift": curves,
        "llg_generator_max_abs": err,
        "difference_dt": dt,
        "gamma": 1.5,
        "damping": 0.7,
    }


def benchmark():
    torch.manual_seed(42)
    shape = (32, 256, 288)
    x = torch.randn(*shape, device="cuda")
    h = torch.randn_like(x) * 0.05
    u = F.normalize(x, dim=-1).requires_grad_()
    field = h.requires_grad_()
    quat = F.normalize(x.view(32, 256, 72, 4), dim=-1).requires_grad_()
    ones = torch.ones(72, device="cuda")
    rms = F.rms_norm(x, (288,)).requires_grad_()
    grad = torch.randn_like(x)
    compiled = torch.compile(mobius_step, fullgraph=True)

    def run(fn, state):
        y = fn(state, field)
        return (y.detach(), *torch.autograd.grad(y, (state, field), grad.view_as(y)))

    ref = run(mobius_step, u)
    actual = run(compiled, u)
    diffs = [(a - b).abs().max().item() for a, b in zip(ref, actual)]
    for a, b in zip(ref, actual):
        torch.testing.assert_close(a, b, rtol=2e-5, atol=2e-5)
    del ref, actual, a, b
    print("compiled step passed", diffs, flush=True)
    results = {}
    for name, fn, state in [
        ("Post-RMSNorm", lambda s, h: F.rms_norm(s + h, (288,), eps=1e-6), rms),
        (
            "SU(2) Triton",
            lambda s, h: triton_su2_spinor_step(s, h.view_as(s), ones, ones, ones, 0.35),
            quat,
        ),
        ("Mobius eager", mobius_step, u),
        ("Mobius compiled", compiled, u),
    ]:
        for _ in range(10):
            run(fn, state)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        samples = []
        for _ in range(7):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(50):
                run(fn, state)
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) / 50)
        peak = torch.cuda.max_memory_allocated()
        results[name] = {"ms": samples, "peak_bytes": peak, "incremental_bytes": peak - base}
    return {
        "shape": shape,
        "seed": 42,
        "dtype": "float32",
        "warmups": 10,
        "repeats": 50,
        "max_abs_y_dx_dh": diffs,
        "measurements": results,
    }
