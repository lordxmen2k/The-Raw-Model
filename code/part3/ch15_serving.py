"""Listing 15.1 - the serving loop: batching and the KV cache.

Run from code/:  python3 part3/ch15_serving.py

Chapter 7 built the model with nn.MultiheadAttention, which computes
the attention over the whole prefix and throws the keys and values
away. That is the right way to train and the wrong way to serve: at
every token the server reads every weight again and recomputes every
row of attention it has already computed.

This listing runs the same weights through a second implementation
that keeps the keys and values, checks that the two agree, and then
measures what the cache buys: the time to generate a token without it
and with it, at four batch sizes, and the memory the cache costs.
"""
import math
import os
import pathlib
import statistics
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import _ref  # noqa: E402
from _ref import CONTEXT, D_MODEL, N_HEADS, N_LAYERS, VOCAB  # noqa: E402

torch.set_num_threads(1)

NEW_TOKENS = 48
PROMPT_LEN = 8
PROMPTS = [
    b"The Moon Agreement has",
    b"Under the Outer Space Treaty,",
    b"The registration of a space object",
    b"Any launching State is liable",
]


def generate_nocache(sm, ids, n_new):
    """The training implementation: the whole prefix, every token."""
    idx = list(ids)
    out = []
    for _ in range(n_new):
        window = torch.tensor([idx[-CONTEXT:]], dtype=torch.long)
        logits = sm.forward(window)
        nxt = int(logits[0, -1].argmax())
        out.append(nxt)
        idx.append(nxt)
    return out


def generate_cached(sm, ids, n_new, cache=None):
    """The serving implementation: the prefix once, then one token."""
    if cache is None:
        cache = sm.new_cache()
    window = torch.tensor([ids[-CONTEXT:]], dtype=torch.long)
    logits = sm.forward(window, cache)
    out = []
    for _ in range(n_new):
        nxt = int(logits[0, -1].argmax())
        out.append(nxt)
        logits = sm.forward(torch.tensor([[nxt]], dtype=torch.long), cache)
    return out


def generate_cached_batch(sm, id_rows, n_new):
    """The same, for a batch of equal-length prompts."""
    B = len(id_rows)
    cache = sm.new_cache()
    x = torch.tensor(id_rows, dtype=torch.long)
    logits = sm.forward(x, cache)
    out = []
    for _ in range(n_new):
        nxt = logits[:, -1, :].argmax(dim=-1)
        out.append(nxt.tolist())
        logits = sm.forward(nxt[:, None], cache)
    return out, cache


def bench(fn, reps=3):
    """The median of three runs. One run of a small workload is noise."""
    times = []
    for _ in range(reps):
        started = time.time()
        fn()
        times.append(time.time() - started)
    return statistics.median(times)


def main():
    torch.manual_seed(0)
    print("THE MODEL")
    print("=" * 68)
    model, ch08_eval = _ref.train_base()
    params = dict(model.named_parameters())
    n_all = sum(p.numel() for p in params.values())
    weight_bytes = sum(p.numel() * p.element_size() for p in params.values())
    sm = _ref.ServingModel(model)
    print("  parameters, tied weight once   %s" % format(n_all, ","))
    print("  weights in float32              %s bytes" % format(weight_bytes, ","))
    print("  chapter 8 evaluation loss       %.4f" % ch08_eval)
    print()

    print("TWO IMPLEMENTATIONS, ONE MODEL")
    print("=" * 68)
    x = torch.tensor([list(PROMPTS[0])], dtype=torch.long)
    with torch.no_grad():
        a, _ = model(x)
        b = sm.forward(x)
    diff = float((a - b).abs().max())
    print("  the module and the serving model agree to 1e-5   %s"
          % (diff < 1e-5))
    print("  the largest difference is %.1e, which is float32" % diff)
    print("  rounding: the two compute the same sum in a different")
    print("  order.")
    print()

    ids = list(PROMPTS[0])[:PROMPT_LEN]
    with torch.no_grad():
        greedy = generate_cached(sm, ids, 40)
    text = bytes(greedy).decode("utf-8", "replace")
    print("WHAT IT GENERATES")
    print("=" * 68)
    print("  prompt: %r" % bytes(ids).decode())
    print("  output: %r" % text)
    print()
    try:
        with torch.no_grad():
            generate_cached(sm, ids, CONTEXT - len(ids) + 1)
    except ValueError as exc:
        print("  one token too many, and the server says so:")
        print("    %s" % exc)
    print()
    print("  the context is a hard limit, not a suggestion. A server")
    print("  that quietly wraps the window changes the model's answer")
    print("  without telling anybody.")
    print()

    print("THE KV CACHE")
    print("=" * 68)
    cache = sm.new_cache()
    with torch.no_grad():
        sm.forward(torch.tensor([ids], dtype=torch.long), cache)
        held = sm.cache_bytes(cache)
    print("  keys and values for %d tokens   %s bytes"
          % (len(ids), format(held, ",")))
    print("  per token                       %d bytes" % (held // len(ids)))
    print()
    print("  the arithmetic: %d layers, %d heads, %d wide, so %d values"
          % (N_LAYERS, N_HEADS, D_MODEL, N_LAYERS * 2 * D_MODEL))
    print("  per token, in float32: %d x %d x 4 = %d bytes"
          % (N_LAYERS * 2, D_MODEL, N_LAYERS * 2 * D_MODEL * 4))
    print()
    print("  the cache is the reason a long context is expensive to")
    print("  serve. A thousand tokens of context on this model cost")
    print("  %s bytes of cache per sequence."
          % format(held * 1000 // len(ids), ","))
    print()

    print("THE ARITHMETIC OF ONE TOKEN")
    print("=" * 68)
    flops = 2 * n_all
    print("  multiply-adds per token          %s" % format(flops, ","))
    print("  weight bytes read per token      %s" % format(weight_bytes, ","))
    print("  arithmetic intensity              %.2f floating-point" % (flops / weight_bytes))
    print("  operations per byte")
    print()
    for B in (1, 2, 4, 8):
        print("    batch %d: %s operations, %s bytes read, %.2f per byte"
              % (B, format(flops * B, ","), format(weight_bytes, ","),
                 flops * B / weight_bytes))
    print()
    print("  at batch one the server reads the whole weight file for")
    print("  every token it writes. That is the definition of a")
    print("  memory-bound workload, and it is why batching is the")
    print("  first thing a serving stack does and not the second.")
    print()

    print("MEASUREMENTS")
    print("=" * 68)
    print("  the timings are printed to standard error, because a number")
    print("  that changes from run to run cannot be compared against a")
    print("  recorded one; the chapter quotes the band and the machine.")
    print("  each figure is the median of three runs.")
    print()

    rows = []
    with torch.no_grad():
        secs = bench(lambda: generate_nocache(sm, ids, NEW_TOKENS))
        rows.append(("no cache, batch 1", secs, NEW_TOKENS / secs))
        secs = bench(lambda: generate_cached(sm, ids, NEW_TOKENS))
        rows.append(("kv cache, batch 1", secs, NEW_TOKENS / secs))
        for B in (2, 4, 8):
            batch_rows = []
            for i in range(B):
                p = list(PROMPTS[i % len(PROMPTS)])[:PROMPT_LEN]
                batch_rows.append(p + [32] * (PROMPT_LEN - len(p)))
            secs = bench(lambda r=batch_rows: generate_cached_batch(sm, r, NEW_TOKENS))
            rows.append(("kv cache, batch %d" % B, secs, B * NEW_TOKENS / secs))

        cache2 = sm.new_cache()
        prefill = bench(lambda: sm.forward(
            torch.tensor([ids], dtype=torch.long), cache2))

        def decode_run():
            c = sm.new_cache()
            with torch.no_grad():
                sm.forward(torch.tensor([ids], dtype=torch.long), c)
                for _ in range(NEW_TOKENS):
                    sm.forward(torch.tensor([[32]], dtype=torch.long), c)
        secs = bench(decode_run)
        rows.append(("prefill then decode", secs, NEW_TOKENS / secs))

    print("  %-34s %10s %10s" % ("configuration", "seconds", "tokens/s"),
          file=sys.stderr)
    for label, secs, tps in rows[:-1]:
        print("  %-34s %10.3f %10.0f" % (label, secs, tps), file=sys.stderr)
    print("  %-34s %10s %10s" % ("prefill, %d tokens" % len(ids), "-", "-"),
          file=sys.stderr)
    print("", file=sys.stderr)

    print()
    print("  the cache is not a small optimisation. Without it, every")
    print("  token costs a forward pass over the whole prefix. With it,")
    print("  the cost of a token is one row of attention and one pass")
    print("  over the weights, whatever the length of the context.")
    print()
    print("  batching is a separate lever, and it works for a different")
    print("  reason: the weights are read once for the whole batch.")
    print("  The two together are what a serving stack is for.")
    print()

    print("WHAT THIS IS NOT")
    print("=" * 68)
    print("  This is a single-process, single-threaded loop with a")
    print("  dictionary for the cache. There is no continuous batching,")
    print("  no paging, no preemption, and no tensor parallelism. The")
    print("  engineering that makes those possible is Chapter 21's")
    print("  subject, and the published designs for it are in the")
    print("  references.")


if __name__ == "__main__":
    main()
