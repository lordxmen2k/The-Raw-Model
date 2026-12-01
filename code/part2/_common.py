"""Shared plumbing for the post-training listings.

The corpus, the model and the batch sampler are the same in every
chapter of Part III, so they live here. Each listing imports what it
needs and prints only what it is about.

Nothing in this file is a hidden dependency: it is 60 lines of code and
the chapters that use it quote it.
"""
import math
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "part1"))

from ch07_model import Model, VOCAB, D_MODEL, N_HEADS, N_LAYERS, CONTEXT  # noqa: E402

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"


def load_corpus(name="plain.txt", limit=None):
    """The corpus as a tensor of byte values."""
    raw = (DATA / name).read_bytes()
    if limit:
        raw = raw[:limit]
    return torch.tensor(list(raw), dtype=torch.long)


def blocks(data, batch, ctx, generator):
    """Contiguous blocks, not shuffled windows."""
    hi = data.numel() - ctx - 1
    starts = torch.randint(0, hi, (batch,), generator=generator)
    x = torch.stack([data[s:s + ctx] for s in starts])
    y = torch.stack([data[s + 1:s + 1 + ctx] for s in starts])
    return x, y


def new_model(seed=0):
    torch.manual_seed(seed)
    return Model()


def param_groups(model, weight_decay=0.1):
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        (no_decay if p.ndim < 2 else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]


def cosine_lr(step, total, base, warmup=None, floor=0.1):
    """Linear warm-up, then cosine decay to a fraction of the peak."""
    if warmup is None:
        warmup = max(1, total // 20)
    if step < warmup:
        return base * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return base * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * t)))
