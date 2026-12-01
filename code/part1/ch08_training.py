"""Listing 8.1 - the training loop, and what it costs.

Run from code/:  python3 part1/ch08_training.py

This is the listing the whole book is for. It reads a corpus, builds
batches, runs a training loop, and prints the loss as it falls. It also
measures itself: the listing reports its own wall-clock time and its
tokens per second, so that the "What this costs" box in the chapter is
a measurement rather than a promise.

The model is the one from Listing 7.1; this listing imports it rather
than repeating it.

Run from the repository root with:

    cd code && python3 part1/ch08_training.py
"""
import math
import pathlib
import sys
import time

import torch

from ch07_model import Model, VOCAB, D_MODEL, N_HEADS, N_LAYERS, CONTEXT

torch.manual_seed(0)
torch.set_num_threads(2)

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"
BATCH = 8
STEPS = 200
LR = 3e-3
EVAL_EVERY = 25


def load_bytes(path, limit=None):
    raw = path.read_bytes()
    if limit:
        raw = raw[:limit]
    return torch.tensor(list(raw), dtype=torch.long)


def batches(data, batch, ctx, generator):
    """Contiguous blocks, not shuffled windows.

    A contiguous block preserves the document's own structure. Shuffling
    windows destroys it, and the model learns the statistics of the
    mixture rather than the statistics of the text.
    """
    hi = data.numel() - ctx - 1
    starts = torch.randint(0, hi, (batch,), generator=generator)
    x = torch.stack([data[s:s + ctx] for s in starts])
    y = torch.stack([data[s + 1:s + 1 + ctx] for s in starts])
    return x, y


def lr_at(step, total, base):
    """Linear warm-up then cosine decay."""
    warmup = max(1, total // 20)
    if step < warmup:
        return base * (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))


@torch.no_grad()
def evaluate(model, data, n_batches, gen):
    model.eval()
    total = 0.0
    for _ in range(n_batches):
        x, y = batches(data, BATCH, CONTEXT, gen)
        _, loss = model(x, y)
        total += loss.item()
    model.train()
    return total / n_batches


@torch.no_grad()
def generate(model, prompt, length=160, temperature=1.0, greedy=False):
    """Decode from the model.

    greedy=True takes the most likely byte every time. That is the
    simplest possible decoder, and on a model this small it collapses:
    the most likely byte is nearly always the space, so the output is
    the prompt followed by an unbroken run of spaces. Temperature
    sampling breaks the tie.
    """
    model.eval()
    idx = torch.tensor([list(prompt)], dtype=torch.long)
    for _ in range(length):
        window = idx[:, -CONTEXT:]
        logits, _ = model(window)
        last = logits[0, -1]
        if greedy:
            nxt = int(last.argmax())
        else:
            probs = torch.softmax(last / temperature, dim=-1)
            nxt = int(torch.multinomial(probs, 1))
        idx = torch.cat([idx, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
    model.train()
    return bytes(idx[0].tolist()).decode("utf-8", "replace")


def main():
    plain = DATA / "plain.txt"
    if not plain.exists():
        print("corpus missing; run python3 build/make_corpus.py")
        return

    data = load_bytes(plain)
    print("THE RUN")
    print("=" * 68)
    print("  corpus                %s bytes" % format(data.numel(), ","))
    print("  tokeniser             one token per byte, vocabulary %d" % VOCAB)
    print("  context               %d tokens" % CONTEXT)
    print("  batch                 %d sequences" % BATCH)
    print("  steps                 %d" % STEPS)
    print("  model                 %d layers, width %d, %d heads, %s parameters"
          % (N_LAYERS, D_MODEL, N_HEADS,
             format(sum(p.numel() for p in Model().parameters()), ",")))
    print("  optimiser             AdamW, peak learning rate %g" % LR)
    print()
    print("  tokens per step       %d" % (BATCH * CONTEXT))
    print("  tokens per run        %s"
          % format(BATCH * CONTEXT * STEPS, ","))

    gen = torch.Generator().manual_seed(0)
    model = Model()
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.ndim < 2 else decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1},
         {"params": no_decay, "weight_decay": 0.0}], lr=LR, betas=(0.9, 0.95))

    print()
    # The timing goes to standard error, not standard output. Wall-clock
    # time is the one quantity in this listing that is not reproducible,
    # and a listing whose printed output changes from run to run cannot
    # be compared against a recorded expectation. The chapter quotes the
    # measured band and the machine it was measured on.
    print("  step   train loss   eval loss   eval ppl   lr")
    started = time.time()
    tokens_done = 0
    for step in range(STEPS):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, STEPS, LR)
        x, y = batches(data, BATCH, CONTEXT, gen)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tokens_done += BATCH * CONTEXT
        if step % EVAL_EVERY == 0 or step == STEPS - 1:
            el = evaluate(model, data, 4, gen)
            print("  %4d   %9.4f   %9.4f   %8.2f   %-8.4f"
                  % (step, loss.item(), el, math.exp(el),
                     opt.param_groups[0]["lr"]))
    elapsed = time.time() - started
    tps = tokens_done / elapsed
    print("", file=sys.stderr)
    print("  wall-clock   %.1f s for %d steps" % (elapsed, STEPS), file=sys.stderr)
    print("  throughput   %.0f tokens/s on %d threads"
          % (tps, torch.get_num_threads()), file=sys.stderr)
    print("", file=sys.stderr)

    print()
    print("WHAT THE MODEL PRODUCES")
    print("=" * 68)
    prompt = b"The Moon has no owner"
    gen = torch.Generator().manual_seed(7)

    torch.manual_seed(7)
    greedy_out = generate(model, prompt, length=60, greedy=True)
    print("  prompt: %r" % prompt.decode())
    print()
    print("  greedy decoding (always take the most likely byte):")
    print("    %r" % greedy_out)
    print()
    print("  that is the prompt followed by an unbroken run of spaces, and")
    print("  it is not a bug. The most likely byte in English prose is the")
    print("  space, so a decoder that always takes the most likely byte")
    print("  will emit the space forever. Greedy decoding is only")
    print("  interesting on a model that has learned enough to have a")
    print("  different opinion.")
    print()
    torch.manual_seed(7)
    sampled = generate(model, prompt, length=160, temperature=0.9)
    print("  temperature sampling at 0.9:")
    # The completion is printed as lines rather than as a repr, so that a
    # newline the model produced is shown as a newline instead of as an
    # escape sequence, and so that the printed output contains no escape
    # that a reader could mistake for stray markup.
    for line in sampled.splitlines():
        line = "".join(ch for ch in line if ch.isprintable())
        print("    " + line)
    print()
    print("  a byte-level model with a few hundred thousand parameters and")
    print("  a few hundred steps produces this. It is not English. It is")
    print("  the statistics of English, sampled: the spaces, the capital")
    print("  letters, the punctuation, the shape of the words. Every one")
    print("  of those is learned, and none of it is understanding.")


if __name__ == "__main__":
    main()
