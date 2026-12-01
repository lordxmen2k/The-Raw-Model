"""Listing 1.1 — what a corpus is before it is a corpus.

Run from code/:  python3 part0/ch01_corpus.py

Every corpus is a decision about what to leave out. This listing takes the
three documents the book ships, measures them, and then shows what happens
to the mixture when the sampling policy changes.
"""
import collections
import pathlib
import unicodedata

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"
DOCS = [("plain", "plain.txt"), ("law", "law.txt"), ("code", "code.txt")]


def read(name):
    p = DATA / name
    if not p.exists():
        return None
    return p.read_text(encoding="utf-8")


def stats(text):
    b = text.encode("utf-8")
    words = text.split()
    lines = text.splitlines()
    multibyte = sum(1 for ch in text if ord(ch) > 127)
    return {
        "bytes": len(b),
        "chars": len(text),
        "words": len(words),
        "lines": len(lines),
        "multibyte_chars": multibyte,
        "bytes_per_char": len(b) / max(1, len(text)),
        "mean_word_len": sum(len(w) for w in words) / max(1, len(words)),
    }


def show(name, s):
    print("  %-6s %9d bytes  %9d chars  %7d words  %6d lines"
          % (name, s["bytes"], s["chars"], s["words"], s["lines"]))
    print("         %6.2f bytes/char  %5.2f chars/word  %6d non-ASCII chars"
          % (s["bytes_per_char"], s["mean_word_len"], s["multibyte_chars"]))


def mixture(texts, weights, temperature):
    """Sample from the components with temperature-scaled probabilities.

    temperature -> 0 concentrates on one component; temperature -> 1 keeps
    the stated weights; large temperature flattens toward uniform.
    """
    import math
    ws = [w ** (1.0 / temperature) for w in weights]
    total = sum(ws)
    return [w / total for w in ws]


def main():
    print("THE THREE DOCUMENTS")
    print("=" * 68)
    loaded = {}
    for name, fn in DOCS:
        t = read(fn)
        if t is None:
            print("  %-6s (not present yet)" % name)
            continue
        loaded[name] = t
        show(name, stats(t))

    if not loaded:
        print()
        print("  No corpus present. Run: python3 build/make_corpus.py")
        return

    print()
    print("THE BYTE HISTOGRAM IS NOT UNIFORM")
    print("=" * 68)
    counts = collections.Counter()
    for t in loaded.values():
        counts.update(t.encode("utf-8"))
    total = sum(counts.values())
    print("  %d distinct byte values occur" % len(counts))
    top = counts.most_common(8)
    for byteval, n in top:
        ch = chr(byteval)
        label = repr(ch) if 32 <= byteval < 127 else "non-ASCII"
        print("    %-10s %8d  %5.2f%%" % (label, n, 100.0 * n / total))
    print("  the most common byte covers %.2f%% of the corpus"
          % (100.0 * top[0][1] / total))

    print()
    print("THE MIXTURE IS A CHOICE")
    print("=" * 68)
    names = [n for n, _ in DOCS if n in loaded]
    sizes = [len(loaded[n].encode("utf-8")) for n in names]
    raw = [s / sum(sizes) for s in sizes]
    print("  a corpus sampled in proportion to size would be:")
    for n, r in zip(names, raw):
        print("    %-6s %5.1f%%" % (n, 100 * r))
    print()
    print("  the same components, sampled at three temperatures:")
    for temp in (0.5, 1.0, 2.0):
        ps = mixture([1.0] * len(names), raw, temp)
        label = "  temperature %.1f" % temp
        print(label)
        for n, p in zip(names, ps):
            print("      %-6s %5.1f%%" % (n, 100 * p))

    print()
    print("  A tokenizer trained on this mixture is judged on the mixture.")
    print("  Change the mixture and you change the model. This is the point")


if __name__ == "__main__":
    main()
