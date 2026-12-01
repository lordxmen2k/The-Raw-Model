"""Listing 5.1 - cross-entropy, perplexity, and what a model actually claims.

Run from code/:  python3 part0/ch05_loss.py

Everything a language model scores is one formula. Knowing it by hand is
what lets you read a training curve and know whether a number is a bug or
a fact.
"""
import math

import numpy as np


def softmax(logits):
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max()          # the shift that stops exp() from overflowing
    e = np.exp(z)
    return e / e.sum()


def cross_entropy(logits, target):
    """-log p(target). One number per example."""
    p = softmax(logits)
    return -math.log(max(p[target], 1e-300))


def perplexity(loss):
    """exp(loss). The number of effective choices the model had."""
    return math.exp(loss)


def main():
    print("THE FORMULA")
    print("=" * 68)
    print("  p_i = exp(z_i) / sum_j exp(z_j)")
    print("  loss = -log p_target")
    print("  perplexity = exp(loss)")

    print()
    print("A CONFIDENT WRONG MODEL AND AN UNSURE RIGHT ONE")
    print("=" * 68)
    cases = [
        ("target is the top logit, but not by much",
         [3.0, 2.0, 0.5], 0),
        ("target is the top logit, decisively",
         [8.0, 1.0, 0.5], 0),
        ("target is the worst logit",
         [8.0, 1.0, 0.5], 2),
    ]
    for label, logits, target in cases:
        p = softmax(logits)
        l = cross_entropy(logits, target)
        print("  %s" % label)
        print("    p = [%s]   loss = %.6f   ppl = %.3f"
              % (", ".join("%.4f" % v for v in p), l, perplexity(l)))

    print()
    print("PERPLEXITY IS A COUNT OF EFFECTIVE CHOICES")
    print("=" * 68)
    print("  %-14s %10s %12s" % ("vocabulary", "loss", "perplexity"))
    for vocab in (2, 10, 100, 1000, 32000, 128256):
        uniform_loss = math.log(vocab)
        print("  %-14d %10.4f %12.2f" % (vocab, uniform_loss, vocab))
    print()
    print("  A model that knows nothing about a vocabulary of size V has")
    print("  loss log(V) and perplexity V. Every point of loss bought is a")
    print("  factor of e removed from the effective number of choices.")

    print()
    print("WHAT THE LOSS DOES NOT TELL YOU")
    print("=" * 68)
    # A model that is confidently wrong and one that is uncertain: same loss
    wrong_confident = cross_entropy([10.0, 0.0], 1)
    uncertain = cross_entropy([0.0, 0.0], 1)
    print("  confidently wrong: loss %.6f" % wrong_confident)
    print("  perfectly uncertain: loss %.6f" % uncertain)
    print("  a loss of %.4f can come from many different models. This is"
          % wrong_confident)
    print("  why a training curve alone never tells you the model is good,")
    print("  only that it is fitting whatever it is being scored on.")

    print()
    print("THE LOSS OVER A WHOLE SEQUENCE")
    print("=" * 68)
    rng = np.random.default_rng(0)
    T = 12
    logits = rng.normal(0.0, 2.0, size=(T, 50))
    targets = rng.integers(0, 50, size=T)
    losses = [cross_entropy(logits[t], int(targets[t])) for t in range(T)]
    mean_loss = sum(losses) / T
    print("  %d positions, mean loss %.6f, perplexity %.3f"
          % (T, mean_loss, perplexity(mean_loss)))
    print("  the mean over positions is the mean over positions, not the")
    print("  loss of the mean. A long document is not one example and")
    print("  averaging inside the softmax is a classic bug.")


if __name__ == "__main__":
    main()
