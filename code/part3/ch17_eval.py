"""Listing 17.1 - evaluation: the harness, and what carries signal.

Run from code/:  python3 part3/ch17_eval.py

A benchmark is a fixed task and a fixed scoring procedure. What this
listing builds is not a benchmark but the thing a benchmark needs: a
harness that runs a set of tasks on a held-out split, reports a
number for each, and says how much of that number is noise.

The tasks are the ones this book has already built: the byte-level
model of Chapter 8, the quantised copy of it from Chapter 13, and the
arithmetic model of Chapter 10. The questions are about the
measurement, not about the model: how many items does a task need
before its score means anything, and what should a comparison between
two models report when the scores are close.
"""
import json
import math
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "part2"))

import _ref  # noqa: E402
from ch10_sft import collate, make_dataset, sft_loss  # noqa: E402
from ch13_quantise import dequantise, quantise  # noqa: E402

torch.set_num_threads(1)

N_TEST = 50
SFT_STEPS = 400
SFT_LR = 3e-3


def wilson(k, n, z=1.96):
    """The Wilson score interval for a proportion.

    The normal approximation is wrong for small counts and for
    proportions near zero, which is exactly where evaluations live.
    The Wilson interval stays inside zero and one and stays sensible
    at k = 0.
    """
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(b, c):
    """The exact two-sided test for paired binary outcomes.

    b is the number of items where the first model was right and the
    second wrong, c the other way round. Under the null hypothesis
    that the two models are equally good, b and c are drawn from a
    binomial with p = 1/2.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


@torch.no_grad()
def next_byte_hits(model, x, y):
    """How often the model's most likely byte is the byte that follows."""
    model.eval()
    logits, _ = model(x)
    pred = logits[:, :-1, :].argmax(dim=-1)
    truth = y[:, 1:]
    hits = (pred == truth)
    model.train()
    return hits


def train_sft(base, rows, steps=SFT_STEPS, lr=SFT_LR, seed=3):
    """Chapter 10's fine-tuning loop, unchanged."""
    torch.manual_seed(seed)
    model = _ref.Model()
    model.load_state_dict(base.state_dict())
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        (no_decay if p.ndim < 2 else decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(seed)
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = _ref.lr_at(step, steps, lr)
        idx = torch.randint(0, len(rows), (8,), generator=gen)
        ids, mask = collate([rows[int(i)] for i in idx])
        loss = sft_loss(model, ids, mask, "response")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return model


def main():
    torch.manual_seed(0)
    print("THE HARNESS")
    print("=" * 68)
    print("  split            the last 15%% of the corpus, 64 blocks")
    print("  seed             every run is seeded; the same command")
    print("                  gives the same numbers")
    print("  metrics          a rate, with an interval, and a count")
    print("  comparison       paired, item by item, where possible")
    print()

    data = _ref.load_bytes(_ref.PLAIN)
    x, y = _ref.heldout(data)
    base, ch08_eval = _ref.train_base()

    @torch.no_grad()
    def loss_on(model):
        model.eval()
        _, loss = model(x, y)
        model.train()
        return loss.item()

    # the quantised copy, from the quantiser of Chapter 13
    params = dict(base.named_parameters())
    mats = {k: v for k, v in params.items() if v.ndim == 2}
    q8 = {}
    state = dict(base.state_dict())
    for name, p in mats.items():
        q, s, g = quantise(p.detach(), 8, None)
        value = dequantise(q, s, None, tuple(p.shape))
        state[name] = value
        if name == "tok.weight":
            state["head.weight"] = value
    int8 = _ref.Model()
    int8.load_state_dict(state)

    base_loss = loss_on(base)
    int8_loss = loss_on(int8)
    base_hits = next_byte_hits(base, x, y)
    int8_hits = next_byte_hits(int8, x, y)

    n_items = base_hits.numel()
    base_correct = int(base_hits.sum())
    int8_correct = int(int8_hits.sum())

    # the arithmetic task: Chapter 10's instruction set, and a held-out
    # set of the same shape
    train_rows = make_dataset(256, seed=11)
    test_rows = make_dataset(N_TEST, seed=99)
    sft = train_sft(base, train_rows)

    @torch.no_grad()
    def answer(model, prompt, length=12):
        model.eval()
        ids = list(prompt.encode())
        for _ in range(length):
            window = torch.tensor([ids[-_ref.CONTEXT:]], dtype=torch.long)
            logits, _ = model(window)
            ids.append(int(logits[0, -1].argmax()))
        model.train()
        return bytes(ids[len(prompt.encode()):]).decode("utf-8", "replace")

    sft_hits = 0
    base_hits_arith = 0
    for prompt, response in test_rows:
        if answer(sft, prompt).strip() == response.strip():
            sft_hits += 1
        if answer(base, prompt).strip() == response.strip():
            base_hits_arith += 1

    uniform_loss = math.log(256)

    print("THE TASKS")
    print("=" * 68)
    print("  %-38s %6s %12s" % ("task", "n", "value"))
    print("  %-38s %6d %12.4f"
          % ("held-out loss, float32", n_items, base_loss))
    print("  %-38s %6d %12.4f"
          % ("held-out loss, int8", n_items, int8_loss))
    print("  %-38s %6d %11.2f%%"
          % ("next byte correct, float32", n_items,
             100.0 * base_correct / n_items))
    print("  %-38s %6d %11.2f%%"
          % ("next byte correct, int8", n_items,
             100.0 * int8_correct / n_items))
    print("  %-38s %6d %11.2f%%"
          % ("arithmetic exact, fine-tuned", N_TEST,
             100.0 * sft_hits / N_TEST))
    print("  %-38s %6d %11.2f%%"
          % ("arithmetic exact, not fine-tuned", N_TEST,
             100.0 * base_hits_arith / N_TEST))
    print("  %-38s %6s %12.4f"
          % ("held-out loss, uniform model", "-", uniform_loss))
    print()

    print("THE INTERVALS")
    print("=" * 68)
    for label, k, n in (
            ("next byte correct, float32", base_correct, n_items),
            ("next byte correct, int8", int8_correct, n_items),
            ("arithmetic exact, fine-tuned", sft_hits, N_TEST),
            ("arithmetic exact, not fine-tuned", base_hits_arith, N_TEST)):
        lo, hi = wilson(k, n)
        print("  %-38s %3d/%-4d  95%% interval  [%5.1f%%, %5.1f%%]"
              % (label, k, n, 100 * lo, 100 * hi))
    print()
    print("  the interval is what the measurement is worth. A score of")
    print("  %.1f%% on %d items is not a score of %.1f%%; it is a score"
          % (100.0 * base_correct / n_items, n_items,
             100.0 * base_correct / n_items))
    print("  somewhere between %.1f%% and %.1f%%."
          % tuple(100 * v for v in wilson(base_correct, n_items)))
    print("  A score of zero on %d items is not a score of zero either:"
          % N_TEST)
    print("  it is a score of somewhere between zero and %.1f%%."
          % (100 * wilson(sft_hits, N_TEST)[1]))
    print()

    print("THE COMPARISON THAT MATTERS")
    print("=" * 68)
    b = int((base_hits & ~int8_hits).sum())
    c = int((~base_hits & int8_hits).sum())
    p = mcnemar_exact(b, c)
    print("  the two models are scored on the same items, so the")
    print("  comparison can be paired rather than treated as two")
    print("  independent samples.")
    print()
    print("    float32 right, int8 wrong     %d" % b)
    print("    float32 wrong, int8 right     %d" % c)
    print("    both right                    %d"
          % int((base_hits & int8_hits).sum()))
    print("    both wrong                    %d"
          % int((~base_hits & ~int8_hits).sum()))
    print("    exact two-sided p             %.3f" % p)
    print()
    print("  the loss difference is %+.4f and the accuracy difference"
          % (int8_loss - base_loss))
    print("  is %+.2f percentage points. The paired test says the two"
          % (100.0 * (int8_correct - base_correct) / n_items))
    print("  models differ on %d items out of %d, and the chance of a"
          % (b + c, n_items))
    print("  split that lopsided by accident is p = %.3f." % p)
    print()
    if p > 0.05:
        print("  that is not a significant difference. A benchmark that")
        print("  reported only the two numbers would have implied one.")
        print("  This is what a benchmark that reports an interval and")
        print("  a paired test looks like, and it is the difference")
        print("  between a measurement and a number.")
    else:
        print("  that is a significant difference at the five per cent")
        print("  level, and it is worth reporting.")
    print()

    # Four decimal places, not six. A loss computed twice on the
    # same machine can differ in the sixth decimal, and an artefact
    # that a reader cannot reproduce byte for byte is not an
    # artefact.
    results = {
        "split": "last 15 per cent of the corpus",
        "items": n_items,
        "tasks": {
            "held_out_loss_float32": round(base_loss, 4),
            "held_out_loss_int8": round(int8_loss, 4),
            "held_out_loss_uniform": round(uniform_loss, 4),
            "next_byte_accuracy_float32": round(base_correct / n_items, 4),
            "next_byte_accuracy_int8": round(int8_correct / n_items, 4),
            "arithmetic_exact_finetuned": round(sft_hits / N_TEST, 4),
            "arithmetic_exact_base": round(base_hits_arith / N_TEST, 4),
        },
        "intervals_95": {
            "next_byte_accuracy_float32": [round(v, 4) for v in
                                           wilson(base_correct, n_items)],
            "next_byte_accuracy_int8": [round(v, 4) for v in
                                        wilson(int8_correct, n_items)],
            "arithmetic_exact_finetuned": [round(v, 4) for v in
                                           wilson(sft_hits, N_TEST)],
            "arithmetic_exact_base": [round(v, 4) for v in
                                      wilson(base_hits_arith, N_TEST)],
        },
        "paired_test_float32_vs_int8": {
            "float32_right_int8_wrong": b,
            "float32_wrong_int8_right": c,
            "exact_p": round(p, 4),
        },
    }
    print("THE RESULTS, AS JSON")
    print("=" * 68)
    print(json.dumps(results, indent=2, sort_keys=True))
    print()
    print("  this is the artefact a benchmark publishes: the numbers,")
    print("  the intervals, the split, and the test. A leaderboard that")
    print("  publishes only the third line of this has published a")
    print("  number without a measurement.")


if __name__ == "__main__":
    main()
