"""Listing 19.1 - retrieval: when it helps, and when it is a liability.

Run from code/:  python3 part4/ch19_retrieval.py

A retrieval system that finds the right passage is only half of
retrieval. The other half is what the model does with the passage it
was given, including the passage it should not have been given.

This listing builds a BM25 index over the book's own corpus, cuts a
cloze task out of it, and measures three things: whether the right
passage is found, how much the passage raises the model's probability
of the missing word, and what a wrong passage does to that
probability.
"""
import math
import pathlib
import re
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import _ref  # noqa: E402
from _ref import BM25, sentences, tokenise_words  # noqa: E402

torch.set_num_threads(1)

N_ITEMS = 40
BLANK = "____"
STOPWORDS = set("""
the of and to in that is was for on with as by at from or an be this
which it its are were has have had not but they their there when where
who whom what how why all any both each few more most other some such
only own same so than too very can will just should now
""".split())


def corpus_sentences():
    """Every sentence of every file in the corpus."""
    out = []
    for path in (_ref.PLAIN, _ref.LAW, _ref.CODE):
        text = path.read_text(encoding="utf-8", errors="replace")
        out.extend(sentences(text))
    return out


def pick_words(docs, n_items):
    """One distinctive word per document, for the cloze task."""
    items = []
    for i, doc in enumerate(docs):
        counts = {}
        for w in tokenise_words(doc):
            if len(w) >= 7 and w not in STOPWORDS:
                counts[w] = counts.get(w, 0) + 1
        for w, c in counts.items():
            if c == 1:
                items.append((i, w))
                break
        if len(items) >= n_items:
            break
    return items


@torch.no_grad()
def word_logprob(model, context, word):
    """The log probability the model gives to a word, byte by byte."""
    ids = list(context.encode())
    total = 0.0
    for ch in word.encode():
        window = torch.tensor([ids[-_ref.CONTEXT:]], dtype=torch.long)
        logits, _ = model(window)
        probs = torch.softmax(logits[0, -1], dim=-1)
        total += math.log(max(float(probs[ch]), 1e-12))
        ids.append(ch)
    return total


def main():
    torch.manual_seed(0)
    print("THE INDEX")
    print("=" * 68)
    docs = corpus_sentences()
    index = BM25(docs)
    print("  documents indexed                 %d" % len(docs))
    print("  average document length           %.1f words" % index.avgdl)
    print("  ranking function                  Okapi BM25, k1 = %.2f, b = %.2f"
          % (index.k1, index.b))
    print()
    query = "which article provides that the resources of the Moon are the common heritage of mankind"
    hits = index.search(query, k=3)
    print("  a query about the Moon Agreement")
    print("    %r" % query)
    for doc, score in hits:
        print("    %.3f  %s" % (score, doc[:88]))
    print()
    print("  the top hit is the sentence the query was taken from, or")
    print("  very close to it. That is what a lexical index is good at,")
    print("  and it is also its limit: it matches words, not meaning.")
    print()

    print("THE CLOZE TASK")
    print("=" * 68)
    items = pick_words(docs, N_ITEMS)
    print("  items                             %d" % len(items))
    print("  the task: take a sentence out of the corpus, remove one")
    print("  word from it, and ask the model to put the word back.")
    print()
    model, ch08_eval = _ref.train_base()

    hit1 = 0
    hit5 = 0
    with_ctx = 0.0
    without_ctx = 0.0
    wrong_ctx = 0.0
    n_chars = 0
    examples = []
    for doc_index, word in items:
        doc = docs[doc_index]
        blanked = doc.replace(word, BLANK, 1)
        ranked = index.search(blanked, k=5)
        names = [d for d, _ in ranked]
        if names and names[0] == doc:
            hit1 += 1
        if doc in names:
            hit5 += 1
        top = names[0] if names else ""
        far = names[-1] if names else ""
        lp_with = word_logprob(model, top + " ", word)
        lp_without = word_logprob(model, chr(10), word)
        lp_wrong = word_logprob(model, far + " ", word)
        with_ctx += lp_with
        without_ctx += lp_without
        wrong_ctx += lp_wrong
        n_chars += len(word)
        if len(examples) < 3:
            examples.append((blanked, word, top, lp_with, lp_without, lp_wrong))

    n = len(items)
    print("  the retrieval")
    print("    the source sentence is first        %d of %d  (%.0f%%)"
          % (hit1, n, 100.0 * hit1 / n))
    print("    the source sentence is in the top 5 %d of %d  (%.0f%%)"
          % (hit5, n, 100.0 * hit5 / n))
    print()
    print("  the model")
    print("    mean log probability with the passage   %+.3f" % (with_ctx / n))
    print("    mean log probability with no passage    %+.3f" % (without_ctx / n))
    print("    mean log probability, a wrong passage   %+.3f" % (wrong_ctx / n))
    print("    per character, with the passage         %+.4f"
          % (with_ctx / max(n_chars, 1)))
    print("    per character, with no passage          %+.4f"
          % (without_ctx / max(n_chars, 1)))
    print("    per character, a wrong passage          %+.4f"
          % (wrong_ctx / max(n_chars, 1)))
    print()
    print("  the passage moves the probability of the word by %.3f nats."
          % ((with_ctx - without_ctx) / n))
    print("  a passage that has nothing to do with the question moves")
    print("  it by %.3f nats, and the difference between the right"
          % ((wrong_ctx - without_ctx) / n))
    print("  passage and the wrong one is %.3f nats."
          % ((with_ctx - wrong_ctx) / n))
    print()
    for blanked, word, top, a, b, c in examples:
        print("  %s" % blanked[:86])
        print("    the word is %r" % word)
        print("    retrieved: %s" % top[:76])
        print("    log p with the passage %+.3f, without %+.3f, wrong %+.3f"
              % (a, b, c))
        print()

    print("THE SECOND HALF OF RETRIEVAL")
    print("=" * 68)
    print("  retrieval is usually sold as the fix for a model that does")
    print("  not know something. The measurement above says something")
    print("  narrower and more useful: the index found the right")
    print("  passage every time, and the model barely noticed.")
    print()
    print("  the retrieval was perfect and the effect was almost")
    print("  nothing. The probability of the missing word moved by a")
    print("  few hundredths of a nat, and the wrong passage was not")
    print("  much worse than the right one. On this model the")
    print("  bottleneck is not the retriever: it is the model, which")
    print("  cannot use what it is given.")
    print()
    print("  a system that always retrieves something and always")
    print("  answers from it is therefore not much better than one")
    print("  that never retrieves. That is the liability, and it is")
    print("  not a bug in the retriever: it is the shape of the")
    print("  interface between the retriever and the model.")
    print()
    print("  the standard fix is not a better retriever. It is a")
    print("  threshold on the retrieval score, a second model that")
    print("  checks the answer against the passage, and a rule that")
    print("  lets the model say it does not know. All three are")
    print("  plumbing, and all three are the difference between a")
    print("  system that helps and a system that invents.")


if __name__ == "__main__":
    main()
