#!/usr/bin/env python3
"""Build the book's corpus mixture.

Three components, deliberately unlike each other, so that the tokenizer
chapter has something real to measure:

  plain.txt  ordinary English prose (from the house's own Moon Slice book)
  law.txt    the space treaties, as published by the United Nations
  code.txt   Python source, from this book's own listings

The mixture is the point. A tokenizer's cost per document is not a property
of the tokenizer alone; it is a property of the tokenizer and the corpus it
will be asked to carry. One vocabulary, three very different distributions.

Everything here is public: the treaties are United Nations documents, the
prose is the author's own under Apache-2.0, and the code is this book's.

This is a MAINTENANCE script, not a build step. The corpus is a frozen
artefact in the repository, like a dataset release. It is deliberately
not regenerated on every build, because the corpus includes a sample of
the book's own listings: if it were rebuilt, every new listing would
change the corpus, which would change the measured byte histogram, which
would invalidate the recorded output of the corpus listing, which would
fail the build. A corpus that moves under you is not a corpus.

Run this deliberately, then re-record the expected outputs:
    python3 build/make_corpus.py
    python3 build/check_listings.py --write
"""
import pathlib, re, subprocess, sys

ROOT = pathlib.Path("/workspace/ai-handbook")
DATA = ROOT / "code" / "data"
DATA.mkdir(parents=True, exist_ok=True)
MOON = pathlib.Path("/workspace/moon-book")

NL = chr(10)


def strip_latex(t):
    t = re.sub(r"(?m)^[ \t]*%.*$", "", t)
    t = re.sub(r"\\begin\{[^}]*\}|\\end\{[^}]*\}", " ", t)
    t = re.sub(r"\\[a-zA-Z@]+\*?(\[[^\]]*\])?(\{[^}]*\})?", " ", t)
    t = re.sub(r"[{}$^_~&\\]", " ", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(NL + r"{3,}", NL + NL, t)
    return t


def main():
    plain = []
    for p in sorted((MOON / "source" / "chapters").glob("ch*.tex")):
        plain.append(strip_latex(p.read_text(encoding="utf-8")))
    if plain:
        text = (NL + NL).join(plain)
        (DATA / "plain.txt").write_text(text, encoding="utf-8")
        print("plain.txt  %8d bytes  (%d chapters)" % (len(text), len(plain)))

    srcs = [
        MOON / "research" / "sources" / "outer-space-treaty-ga-res-2341-xxii.pdf",
        MOON / "research" / "sources" / "moon-agreement-ga-res-34-68.pdf",
        MOON / "research" / "sources" / "benefits-declaration-ga-res-51-122.pdf",
    ]
    law = []
    for p in srcs:
        if not p.exists():
            print("missing:", p.name)
            continue
        r = subprocess.run(["pdftotext", "-layout", str(p), "-"],
                           capture_output=True, text=True)
        law.append(r.stdout)
    if law:
        text = (NL + NL).join(law)
        (DATA / "law.txt").write_text(text, encoding="utf-8")
        print("law.txt    %8d bytes  (%d documents)" % (len(text), len(law)))

    code = []
    for p in sorted((ROOT / "code").rglob("*.py")):
        if "expected" in p.parts:
            continue
        code.append(p.read_text(encoding="utf-8"))
    if code:
        text = (NL + NL).join(code)
        (DATA / "code.txt").write_text(text, encoding="utf-8")
        print("code.txt   %8d bytes  (%d files)" % (len(text), len(code)))


if __name__ == "__main__":
    sys.exit(main())
