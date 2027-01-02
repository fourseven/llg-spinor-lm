"""Sphere actions of Spin+(D,1) and passive rotary attention.

All state updates use rational arithmetic. Supply unit inputs and keep the
recurrent state in FP32 or FP64. The sphere is the projectivized light cone:
these are vector actions, with no exponentially large Clifford matrices.
"""

import math

import torch
import torch.nn.functional as F


def dot(x, y):
    return (x * y).sum(-1, keepdim=True)


def boost(x, b):
    """Boundary Mobius translation, for ||b|| < 1. Inverse is boost(y, -b).

    For unit x, ||(1-b²)x + 2(1+x.b)b||² = (1+b²+2x.b)².
    The denominator is at least (1-||b||)².
    """
    b2, xb = dot(b, b), dot(x, b)
    return x + 2 * ((1 + xb) * b - (b2 + xb) * x) / (1 + b2 + 2 * xb)


def cayley(x, u):
    """Cayley rotation. In 3D use [u]×, otherwise use disjoint 2-planes.

    For even D, u contains D/2 half-angle tangents. An odd trailing
    coordinate is fixed (except in the special 3D cross-product case).
    """
    if x.size(-1) == 3:
        u2 = dot(u, u)
        return x + 2 * (dot(x, u) * u + torch.linalg.cross(u, x) - u2 * x) / (1 + u2)
    n = x.size(-1) // 2
    a, b = x[..., :n], x[..., n : 2 * n]
    u2 = u.square()
    y = torch.cat((a - 2 * u * (u * a + b) / (1 + u2), b + 2 * u * (a - u * b) / (1 + u2)), dim=-1)
    return torch.cat((y, x[..., -1:]), -1) if x.size(-1) % 2 else y


def mobius_step(x, field, dt=0.35, gamma=1.0, damping=1.0):
    """Cayley followed by a bounded boost. The boost norm is at most 1/2.

    D=3 has infinitesimal generator gamma H×x + damping (H-(x.H)x),
    matching r2_common.llg_step. This is an exact group action for each
    frozen field, not the exact time exponential of the LLG ODE.
    """
    field = field.to(x.dtype)
    axis = field if x.size(-1) == 3 else field[..., : x.size(-1) // 2]
    y = cayley(x, (dt * 0.5) * gamma * axis)
    v = (dt * 0.5) * damping * field
    return boost(y, v / (1 + dot(v, v)))


def zeeman_cap(x, anchor, radius=0.5):
    """Bound Zeeman energy 1-<anchor,x> using an axial Clifford boost.

    For unit x and anchor a, t=(x-(a.x)a)/(1+a.x) is the stereographic
    coordinate. Outside radius R replace t by 2t/(1+||t||²/R²), i.e.
    dilate by an axial boost, then invert the chart. The new radius is
    <= R by AM-GM. At the antipode take the continuous limit a. Inside
    the cap use identity. This bounds drift, not rank for arbitrary inputs.
    """
    if radius <= 0:
        raise ValueError("radius must be positive")
    c = dot(x, anchor)
    # Cancel (1+c) analytically using ||x-ca||² = 1-c².
    t = 2 * (x - c * anchor) / ((1 + c) + (1 - c) / radius**2)
    t2 = dot(t, t)
    y = ((1 - t2) * anchor + 2 * t) / (1 + t2)
    return torch.where(c < (1 - radius**2) / (1 + radius**2), y, x)


def passive_rates(raw_decay, key_score=None, eps=1e-3):
    """Positive rates for exp((-rate + i omega) delta), delta >= 0.

    Smooth in the causal lag and parameters. Key selectivity modulates
    the rate in [eps, 2-eps] times its baseline, with neutral score zero.
    """
    if not 0 < eps <= 1:
        raise ValueError("eps must be in (0, 1]")
    rate = F.softplus(raw_decay).view(1, -1, 1)
    if key_score is not None:
        rate = rate * (eps + (2 - 2 * eps) * torch.sigmoid(key_score))
    return rate


def loxo_rel(q, k, v, cos, sin, raw_decay, selective=True, haar=True, eps=1e-3):
    """Causal attention, inputs (batch, heads, time, width).

    cos/sin are (time, width/2) rotary tables. On full-D unit queries
    and keys, log weights are beta <R_i q_i,R_j k_j> - rate_j (i-j).
    The radial factor multiplies unnormalized attention weights.
    """
    _, heads, length, width = q.shape
    d = heads * width

    def unit(z):
        z = z.transpose(1, 2).float()
        return F.normalize(z.flatten(2), dim=-1).view_as(z).transpose(1, 2)

    def rotate(z):
        c, s = cos[:length], sin[:length]
        a, b = z[..., ::2], z[..., 1::2]
        return torch.stack((c * a - s * b, c * b + s * a), -1).flatten(-2).to(v.dtype)

    q, k = unit(q), unit(k)
    score = k.sum(-1) * math.sqrt(heads) if selective else None
    rates = passive_rates(raw_decay, score, eps)
    pos = torch.arange(length, device=q.device, dtype=q.dtype)
    lag = pos[:, None] - pos[None, :]
    bias = (-lag * rates.unsqueeze(-2)).masked_fill(lag < 0, -torch.inf)
    beta = (d if haar else 1) / math.sqrt(width)
    return F.scaled_dot_product_attention(
        rotate(q), rotate(k), v, attn_mask=bias.to(v.dtype), scale=beta
    )
