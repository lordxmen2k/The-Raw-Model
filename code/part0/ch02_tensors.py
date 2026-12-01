"""Listing 2.1 — tensors, shapes, and the three operations.

Run from code/:  python3 part0/ch02_tensors.py

A transformer is not complicated. It is a small number of operations
repeated many times, and every bug in a training stack is a shape bug or a
dtype bug wearing a costume. This listing builds the vocabulary-to-embedding
step by hand so that the shapes are visible.
"""
import numpy as np

np.set_printoptions(precision=3, suppress=True, linewidth=100)

VOCAB = 11
BATCH = 2
T = 4
D = 3


def one_hot(ids, vocab):
    out = np.zeros((len(ids), vocab), dtype=np.float64)
    for r, i in enumerate(ids):
        out[r, i] = 1.0
    return out


def embed(ids, vocab, dim, seed=0):
    """A lookup table. The weight matrix is (vocab, dim); a token is a row."""
    rng = np.random.default_rng(seed)
    table = rng.normal(0.0, 1.0, size=(vocab, dim))
    return table[ids]


def main():
    print("ONE TOKEN IS AN INDEX")
    print("=" * 68)
    ids = [[1, 4, 7, 2], [3, 3, 9, 10]]
    for row in ids:
        print("    %s" % row)
    print("  the vocabulary has %d tokens, so every token is an int in [0, %d]"
          % (VOCAB, VOCAB - 1))

    print()
    print("ONE TOKEN AS A ONE-HOT VECTOR")
    print("=" * 68)
    oh = one_hot(ids[0], VOCAB)
    print("    shape %s" % (oh.shape,))
    print(oh)
    print("  %d numbers to carry one symbol. This is why nobody does it."
          % VOCAB)

    print()
    print("ONE TOKEN AS AN EMBEDDING")
    print("=" * 68)
    e = embed(np.array(ids[0]), VOCAB, D)
    print("    shape %s" % (e.shape,))
    print(e)
    print("  %d numbers to carry one symbol, and they can be learned."
          % D)
    print("  the same token always gets the same vector: that is the lookup.")

    print()
    print("A BATCH IS A STACK OF THOSE")
    print("=" * 68)
    e_all = embed(np.array(ids), VOCAB, D)
    print("    shape %s   (batch, time, dim)" % (e_all.shape,))
    print("  note that the middle axis is time, and every row is padded")
    print("  to the same length. Padding is not optional; ragged batches")
    print("  do not exist in a tensor.")

    print()
    print("THE THREE THINGS A TRANSFORMER DOES")
    print("=" * 68)
    # 1. mix: a matrix multiply
    W = np.arange(1, 4 * 4 + 1, dtype=np.float64).reshape(4, 4) / 10.0
    x = np.arange(1, 4 + 1, dtype=np.float64)
    print("  1. mix      (x @ W)        %s -> %s" % (x.shape, (x @ W).shape))
    print("     ", x @ W)

    # 2. gate: a nonlinearity
    g = np.tanh(x)
    print("  2. gate     (tanh(x))      %s -> %s" % (x.shape, g.shape))
    print("     ", g)

    # 3. attend: a weighted sum over the time axis
    scores = np.array([0.1, 0.9, 0.2, 0.3])
    ex = np.exp(scores - scores.max())
    att = ex / ex.sum()
    print("  3. attend  (softmax over time)")
    print("      scores  ", scores)
    print("      weights ", np.round(att, 3), " sum =", round(att.sum(), 12))
    print("      value   ", np.round(att @ np.arange(4.0), 3))

    print()
    print("  A transformer block is these three, with residual streams")
    print("  and normalisation wrapped around them. Everything else in")
    print("  this book is a consequence of the shape.")


if __name__ == "__main__":
    main()
