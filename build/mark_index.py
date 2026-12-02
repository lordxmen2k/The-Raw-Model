#!/usr/bin/env python3
"""Insert index marks into the chapter sources.

One mark per term per chapter: the first occurrence of the term in each
chapter file gets an \idx{entry} immediately after it.

The script is idempotent and safe to re-run: it removes every mark it has
placed before it places any, so a mark can never end up nested inside
another one. A nested \index is a runaway recursion, and the build dies
with a TeX capacity error that explains nothing.

Marks are not placed inside a \label, a heading, a \caption or an \item
argument, because those are written to an auxiliary file and read back,
where an \index expands again. Nor inside a verbatim region, where the
mark would be printed as literal text.
"""
import glob
import os
import re
import sys

TERMS = [
    ("Agent", r"\bagent\b"),
    ("Autodiff", r"autodiff|automatic differentiat"),
    ("Attention", r"attention"),
    ("Batch", r"\bbatch\b"),
    ("Benchmark", r"benchmark"),
    ("BM25", r"BM25"),
    ("Byte-pair encoding", r"byte-pair|byte pair"),
    ("Checkpoint", r"checkpoint"),
    ("Context length", r"context length"),
    ("Distillation", r"distill"),
    ("Embedding", r"embedding"),
    ("Epoch", r"\bepoch\b"),
    ("Fertility", r"fertility"),
    ("Fingerprint", r"fingerprint"),
    ("FLOP", r"FLOP"),
    ("Gradient", r"gradient"),
    ("GRPO", r"GRPO"),
    ("Inference", r"inference"),
    ("KV cache", r"KV cache"),
    ("Loss", r"\bloss\b"),
    ("LoRA", r"LoRA"),
    ("MFU", r"MFU"),
    ("Mixture", r"mixture"),
    ("Muon", r"Muon"),
    ("Perplexity", r"perplexity"),
    ("Post-training", r"post-training"),
    ("Quantisation", r"quantis|quantiz"),
    ("Retrieval", r"retriev"),
    ("Reinforcement learning", r"reinforcement learning"),
    ("RLVR", r"RLVR"),
    ("Scaling law", r"scaling law"),
    ("Speculative decoding", r"speculative"),
    ("Softmax", r"softmax"),
    ("Temperature", r"temperature"),
    ("Token", r"\btoken\b"),
    ("Tokeniser", r"tokeniser|tokenizer"),
    ("Tool", r"\btool\b"),
    ("Transformer", r"transformer"),
    ("Weights", r"\bweights?\b"),
]

BLOCKED = re.compile(
    r"\\(label|caption|texttt|code|chapter|section|subsection|part|title|item)\["
    r"|\\(label|caption|texttt|code|chapter|section|subsection|part|title|"
    r"ref|eqref|pageref)\{"
    # A listing argument is a file path, and a path can contain the
    # word an index term is looking for: ch13_quantise.py contains
    # "quantise". A mark placed inside the argument would be printed
    # literally inside the listing, so listings are blocked too.
    r"|\\(codelisting|codeoutput)\{")
MARK = re.compile(r"\\idx\{[^{}]*\}")
VERB_START = re.compile(r"\\begin\{(codeblock|verbatim|leanquote|Verbatim)\}")
VERB_END = re.compile(r"\\end\{(codeblock|verbatim|leanquote|Verbatim)\}")


def bounded(pattern):
    out = []
    for part in pattern.split("|"):
        if part.startswith("\\b") or part.endswith("\\b"):
            out.append(part)
        else:
            out.append(r"\b%s\b" % part)
    return "|".join(out)


def strip_marks(text):
    previous = None
    while previous != text:
        previous = text
        text = MARK.sub("", text)
    return text


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    files = sorted(glob.glob(os.path.join(root, "source", "chapters", "ch*.tex")))
    total = 0
    for path in files:
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read()
        text = strip_marks(text)
        lines = text.split("\n")
        verbatim = False
        for entry, pattern in TERMS:
            placed = False
            for n, line in enumerate(lines):
                if verbatim:
                    if VERB_END.search(line):
                        verbatim = False
                    continue
                if VERB_START.search(line):
                    verbatim = True
                    continue
                if line.lstrip().startswith("%"):
                    continue
                if BLOCKED.search(line):
                    continue
                spans = [m.span() for m in MARK.finditer(line)]
                match = None
                for candidate in re.finditer(bounded(pattern), line):
                    if any(a <= candidate.start() < b for a, b in spans):
                        continue
                    match = candidate
                    break
                if not match:
                    continue
                lines[n] = (line[:match.end()] + ("\\idx{%s}" % entry)
                            + line[match.end():])
                placed = True
                break
            if placed:
                total += 1
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines))
    print("marks inserted:", total)
    return 0


if __name__ == "__main__":
    sys.exit(main())
