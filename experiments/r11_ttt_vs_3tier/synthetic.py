"""Mixed final-query tasks. Independent, replayable batches with disjoint streams."""

import hashlib

import numpy as np
import torch

LENGTHS = (256, 512, 1024, 2048)
N = 256
BS = 32
VALUES = 32
V0 = 64


def generate(split, length, index, n=BS):
    """Even rows have a single binding. Odd rows have four distinct bindings."""
    assert split in ("train", "test") and length in LENGTHS and n % 2 == 0
    rng = np.random.default_rng(
        np.random.SeedSequence([911, split == "test", length, index])
    )
    r = length // 4 - 1
    row = np.arange(n)
    query = rng.integers(0, 32, n)
    keys = rng.integers(0, 31, (n, r))
    keys += keys >= query[:, None]
    values = rng.integers(0, VALUES, (n, r))
    # One designated key per sequence. The last binding is never in the read chunk.
    bindings = rng.random((n, VALUES)).argsort(axis=1)[:, :4]
    for j in range(4):
        subset = row if j == 0 else row[1::2]
        loc = rng.integers(
            j * r // 4, (j + 1) * r // 4 if j < 3 else r - 4, len(subset)
        )
        keys[subset, loc] = query[subset]
        values[subset, loc] = bindings[subset, j]
    x = np.empty((n, r + 1, 4), dtype=np.int64)
    x[:, :-1, 0] = 1
    x[:, :-1, 1] = 2
    x[:, :-1, 2] = keys + 16
    x[:, :-1, 3] = values + V0
    x[:, -1] = [3, 4, 2, 0]
    x[:, -1, 3] = query + 16
    answers = bindings[row, (row % 2) * 3] + V0
    return torch.from_numpy(x.reshape(n, length)), torch.from_numpy(answers)


def fingerprints(x):
    return {hashlib.sha256(row.tobytes()).digest() for row in x.numpy()}


def evaluation():
    return {t: generate("test", t, 0, N * 2) for t in LENGTHS}
