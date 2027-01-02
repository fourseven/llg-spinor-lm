"""9C. Reuse the Round 8 controls, memory and fixed-target protocol."""

import gc
import hashlib
import math
import time

import torch
import torch.nn.functional as F
from torch import nn

from experiments import r8_controlled_ablation as r8
from llg_spinor.spin_d1 import loxo_rel, mobius_step, zeeman_cap

D, H, STEPS, BS, T = 288, 6, 1500, 32, 256
MODES = ("decay", "full", "rope", "post", "no_select", "no_cap", "no_haar")
CONFIG = {
    "dataset": "Salesforce/wikitext",
    "subset": "wikitext-103-raw-v1",
    "tokenizer": "tiktoken gpt2 encode_ordinary per nonblank row",
    "train_min_tokens": 15_000_000,
    "data_seed": 12345,
    "steps": STEPS,
    "batch": BS,
    "context": T,
    "width": D,
    "heads": H,
    "layers": 6,
    "llama_ff": 768,
    "loop_ff": 1920,
    "loop_unique_blocks": 3,
    "passes": 2,
    "memory": "R8 FastThreeTierMemory",
    "optimizer": "AdamW",
    "lr": 6e-4,
    "hash_lr": 0.0018,
    "weight_decay": 0.1,
    "hash_weight_decay": 0.0,
    "betas": [0.9, 0.95],
    "clip": 1.0,
    "warmup": 100,
    "schedule": "linear then cosine to 10%",
    "gamma": 1.0,
    "damping": 1.0,
    "dt": 0.35,
    "radius": 0.5,
    "spin_field_scale": 3 / math.sqrt(D),
    "eps": 0.001,
    "rope_base": 10000,
    "decay_init": [-5.5, 0.0],
    "haar": D / math.sqrt(D // H),
    "standard": 1 / math.sqrt(D // H),
    "spans": 80,
    "span_tokens": 256,
    "lengths": [256, 512, 1024, 2048],
}


class Shared(nn.Module):
    """Three blocks visited twice. Only channel gains and rates vary by pass."""

    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.proj = nn.Linear(D, D, bias=False)
        self.mlp = r8.SwiGLU(D, 1920)
        self.gain = nn.Parameter(torch.ones(2, 2, D))
        if mode != "post":
            self.raw = nn.Parameter(torch.linspace(-5.5, 0.0, H).repeat(2, 1))

    def update(self, x, h, anchor):
        y = mobius_step(x, h.float() * CONFIG["spin_field_scale"])
        return y if self.mode == "no_cap" else zeeman_cap(y, anchor)

    def forward(self, x, anchor, cos, sin, loop):
        b, t, _ = x.shape
        post = self.mode == "post"
        g1, g2 = self.gain[loop]
        z = x if post else x * math.sqrt(D) * g1
        q, k, v = [a.view(b, t, H, -1).transpose(1, 2) for a in self.qkv(z).chunk(3, -1)]
        if post:
            a = F.scaled_dot_product_attention(
                r8.apply_standard_rope(q, cos, sin),
                r8.apply_standard_rope(k, cos, sin),
                v,
                is_causal=True,
            )
        else:
            a = loxo_rel(
                q, k, v, cos, sin, self.raw[loop], self.mode != "no_select", self.mode != "no_haar"
            )
        h = self.proj(a.transpose(1, 2).reshape(b, t, D))
        if post:
            x = F.rms_norm(x + h, (D,), g1, eps=1e-6)
            return F.rms_norm(x + self.mlp(x), (D,), g2, eps=1e-6)
        x = self.update(x, h, anchor)
        return self.update(x, self.mlp(x * math.sqrt(D) * g2), anchor)


class Looped(r8.Round8LM):
    def __init__(self, vocab, mode):
        # Construct parent first to preserve exactly the R8 memory initialization.
        super().__init__(vocab, 2048, D, H, 6, arch="llama", use_decay=mode != "post")
        self.blocks = nn.ModuleList(Shared(mode) for _ in range(3))
        self.mode = mode

    def forward(self, idx, targets=None):
        x = self.tok_emb(idx)
        anchor = None
        if self.mode != "post":
            x = anchor = F.normalize(x, dim=-1)
        for loop in range(2):
            for block in self.blocks:
                x = block(x, anchor, self.rope_cos, self.rope_sin, loop)
        if self.mode != "post":
            x = x * math.sqrt(D)
        logits = self.memory.enrich_and_add_copy(idx, x, self.lm_head, self.norm_f)
        loss = None if targets is None else F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss


def build(mode, vocab):
    if mode in ("rope", "decay"):
        return r8.Round8LM(vocab, 2048, D, H, 6, arch="llama", use_decay=mode == "decay")
    return Looped(vocab, mode)


def data():
    enc = r8.tiktoken.get_encoding("gpt2")
    ds = r8.load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")

    def tokenize(split, limit=None):
        tokens = []
        for line in ds[split]["text"]:
            if line and not line.isspace():
                tokens.extend(enc.encode_ordinary(line))
                if limit and len(tokens) >= limit:
                    break
        return torch.tensor(tokens, dtype=torch.int32)

    train, val = tokenize("train", 15_000_000), tokenize("validation")
    starts = torch.randint(
        0, len(train) - T - 1, (STEPS, BS), generator=torch.Generator().manual_seed(12345)
    )
    stride = max((len(val) - T - 2) // (35 * BS), 1)
    val_ix = (torch.arange(35 * BS) * stride % (len(val) - T - 1)).view(35, BS)
    ends = torch.arange(80) * ((len(val) - 2048 - 2) // 80) + 2048
    return train, val, starts, val_ix, ends, enc.n_vocab


def experiment(device, mode, seed, dataset, pilot=False):
    train, val, starts, val_ix, ends, vocab = dataset
    torch.manual_seed(seed)
    model = build(mode, vocab).to(device)
    steps = 12 if pilot else STEPS

    def amp():
        return torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda")

    def batch(src, ix, length=T):
        tokens = src[ix[:, None] + torch.arange(length + 1)].long().to(device)
        return tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()

    @torch.no_grad()
    def validate(n):
        model.eval()
        losses = []
        for ix in val_ix[:n]:
            with amp():
                losses.append(model(*batch(val, ix))[1].item())
        model.train()
        return math.exp(sum(losses) / len(losses))

    @torch.no_grad()
    def sweep():
        model.eval()
        out = {}
        for length in CONFIG["lengths"]:
            ce = []
            for e in ends.split(4096 // length):
                x, y = batch(val, e - length, length)
                with amp():
                    logits, _ = model(x)
                    losses = F.cross_entropy(
                        logits[:, -T:].reshape(-1, vocab), y[:, -T:].reshape(-1), reduction="none"
                    )
                ce.extend(losses.view(-1, T).mean(-1).tolist())
            out[str(length)] = {"ppl": math.exp(sum(ce) / len(ce)), "span_ce": ce}
        return out

    core = [p for n, p in model.named_parameters() if "hash_table" not in n]
    table = [p for n, p in model.named_parameters() if "hash_table" in n]
    opt = torch.optim.AdamW(
        [
            {"params": core, "lr": 0.0006, "weight_decay": 0.1},
            {"params": table, "lr": 0.0018, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
    )
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            (s + 1) / 100
            if s < 100
            else 0.1 + 0.45 * (1 + math.cos(math.pi * (s - 100) / (STEPS - 100)))
        ),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    r = {
        "seed": seed,
        "mode": mode,
        "steps": steps,
        "tokens": steps * T * BS,
        "params": sum(p.numel() for p in model.parameters()),
        "block_params": sum(p.numel() for p in model.blocks.parameters()),
        "validation": [],
        "train_ce": [],
        "grad_norm": [],
        "skipped": [],
    }
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    for i in range(steps + 1):
        if i % 500 == 0 or i == steps:
            ppl = validate(1 if pilot else 20)
            r["validation"].append({"step": i, "ppl": ppl})
            print(seed, mode, i, ppl, round(time.monotonic() - start, 2), flush=True)
            if i == steps:
                break
        elif i == 12 or i % 100 == 0:
            if i == 12:
                r["time_at_12_s"] = time.monotonic() - start
            print(mode, i, round(time.monotonic() - start, 2), flush=True)
        opt.zero_grad(set_to_none=True)
        with amp():
            loss = model(*batch(train, starts[i]))[1]
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        r["train_ce"].append(loss.item())
        r["grad_norm"].append(norm if math.isfinite(norm) else None)
        if not math.isfinite(norm):
            r["skipped"].append(i)
        scaler.step(opt)
        scaler.update()
        sched.step()
    r["train_s"] = time.monotonic() - start
    if not pilot:
        r["fixed"] = sweep()
        r["val_ppl_35b"] = validate(35)
        print(mode, {k: v["ppl"] for k, v in r["fixed"].items()}, flush=True)
    if device == "cuda":
        r["peak_bytes"] = torch.cuda.max_memory_allocated()
    r["wall_s"] = time.monotonic() - start
    return r


def run(device, stage, results, save):
    dataset = data()
    train, val, _starts, _val_ix, ends, vocab = dataset
    results["config"] = CONFIG
    results["data"] = {
        "train": len(train),
        "val": len(val),
        "vocab": vocab,
        "ends": ends.tolist(),
        "sha256": {
            name: hashlib.sha256(t.numpy().tobytes()).hexdigest()
            for name, t in zip(("train", "val", "starts", "val_ix"), dataset)
        },
    }
    print("tokens", len(train), len(val), flush=True)
    seed = 43 if stage == "extra" else 42
    modes = {"c": MODES, "extra": ("decay", "full", "no_cap"), "pilot": MODES[:2]}
    for mode in modes[stage]:
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        save(mode, experiment(device, mode, seed, dataset, stage == "pilot"))
