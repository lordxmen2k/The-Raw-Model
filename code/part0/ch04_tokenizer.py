"""Listing 4.1 - byte-pair encoding, from first principles.

Run from code/:  python3 part0/ch04_tokenizer.py

A byte-pair encoder is a compression algorithm that happens to be usable as
a tokenizer. You start with the 256 possible bytes, count adjacent pairs,
merge the most frequent pair, and repeat until the vocabulary is the size
you wanted. Everything else about it is bookkeeping.

The payoff is at the end of this listing: the same vocabulary, applied to
three different documents, costs a different number of tokens in each. That
difference is what a corpus mixture is really buying you, and it is the
reason a tokenizer trained on English prose can be quietly expensive on
code.
"""
import collections
import pathlib
import sys

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"


class BytePairEncoder:
    """Byte-level BPE. The vocabulary always starts as the 256 bytes."""

    def __init__(self, vocab_size=300):
        if vocab_size < 256:
            raise ValueError("a byte-level vocabulary cannot be smaller than 256")
        self.vocab_size = vocab_size
        self.merges = []          # list of (left_id, right_id) -> new_id
        self.inv = {i: bytes([i]) for i in range(256)}
        self._table = None

    # ---- training ---------------------------------------------------------
    def _symbols(self, ids):
        return tuple(ids)

    def train(self, text, verbose=False):
        ids = list(text.encode("utf-8"))
        n_merges = self.vocab_size - 256
        for step in range(n_merges):
            pairs = collections.Counter(
                zip(self._symbols(ids)[:-1], self._symbols(ids)[1:]))
            if not pairs:
                break
            (a, b), count = pairs.most_common(1)[0]
            new_id = 256 + len(self.merges)
            self.merges.append((a, b))
            self.inv[new_id] = self.inv[a] + self.inv[b]

            # rewrite the sequence
            out, i = [], 0
            syms = list(self._symbols(ids))
            while i < len(syms):
                if i < len(syms) - 1 and syms[i] == a and syms[i + 1] == b:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(syms[i])
                    i += 1
            ids = out
            if verbose and step % 50 == 0:
                print("    merge %3d: %r + %r -> %r  (%d occurrences)"
                      % (step, self.inv[a], self.inv[b], self.inv[new_id], count))
        self._cache = {}
        return self

    # ---- encoding ---------------------------------------------------------
    def _encode_symbols(self, ids):
        out = list(ids)
        for a, b, new_id in self._merge_table():
            merged = []
            i = 0
            while i < len(out):
                if i < len(out) - 1 and out[i] == a and out[i + 1] == b:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(out[i])
                    i += 1
            out = merged
        return out

    def _merge_table(self):
        """(left, right, new_id) for each merge, in order."""
        if getattr(self, "_table", None) is None:
            self._table = [(a, b, 256 + i)
                           for i, (a, b) in enumerate(self.merges)]
        return self._table

    def encode(self, text):
        return self._encode_symbols(list(text.encode("utf-8")))

    def decode(self, ids):
        return b"".join(self.inv[i] for i in ids).decode("utf-8", "replace")

    # ---- the measurement that matters -------------------------------------
    def fertility(self, text):
        """Tokens per byte. Lower is better for this document."""
        raw = len(text.encode("utf-8"))
        n = len(self.encode(text))
        return (n / raw if raw else 0.0), n, raw


def main():
    plain = DATA / "plain.txt"
    law = DATA / "law.txt"
    code = DATA / "code.txt"

    if not plain.exists():
        print("  corpus not built. Run: python3 build/make_corpus.py")
        return

    corpus = plain.read_text(encoding="utf-8")
    print("TRAINING THE ENCODER")
    print("=" * 68)
    print("  corpus: %d bytes of English prose" % len(corpus.encode("utf-8")))
    bpe = BytePairEncoder(vocab_size=300)
    bpe.train(corpus, verbose=True)
    print("  vocabulary: %d tokens (%d merges over the 256 bytes)"
          % (256 + len(bpe.merges), len(bpe.merges)))

    print()
    print("ROUND TRIP")
    print("=" * 68)
    sample = corpus[5000:5400]
    ids = bpe.encode(sample)
    back = bpe.decode(ids)
    print("  %d characters -> %d tokens -> %d characters" % (len(sample), len(ids), len(back)))
    print("  identical: %s" % (back == sample))
    # Whitespace inside a token is folded to single spaces. This is not
    # only tidier: the sweep that checks the built PDF treats a literal
    # escape sequence or an angle-bracketed token in the printed text as
    # a stray markup marker, and the book prints this listing verbatim.
    # A listing that emits its own markup is a listing that trips the
    # gate that is supposed to be checking it.
    def show(s):
        return " ".join(s.split()) or "(break)"

    print("  the first few tokens, decoded back to text:")
    print("    %s" % " ".join(
        "[" + show(bpe.inv[i].decode("utf-8", "replace")) + "]"
        for i in ids[:12]))

    print()
    print("THE SAME VOCABULARY, THREE DOCUMENTS")
    print("=" * 68)
    print("  %-8s %10s %10s %10s" % ("document", "bytes", "tokens", "tokens/byte"))
    rows = [("plain", plain), ("law", law), ("code", code)]
    for name, path in rows:
        if not path.exists():
            print("  %-8s (not present yet)" % name)
            continue
        text = path.read_text(encoding="utf-8")
        f, n, raw = bpe.fertility(text)
        print("  %-8s %10d %10d %10.4f" % (name, raw, n, f))
    print()
    print("  The encoder was trained on one of these. The others are")
    print("  what the mixture has to pay for.")


if __name__ == "__main__":
    main()
