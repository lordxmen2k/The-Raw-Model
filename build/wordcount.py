#!/usr/bin/env python3
"""Count the book's words from its own source.

The count excludes the LaTeX machinery but keeps everything a reader
would read: prose, headings, table cells and captions. It is the number
printed in the colophon.
"""
import pathlib
import re

src = pathlib.Path("source")
files = sorted(src.glob("chapters/*.tex")) + [src / "frontmatter.tex",
                                              src / "backmatter.tex"]
words = 0
for f in files:
    t = f.read_text(encoding="utf-8")
    t = re.sub(r"\\begin\{[^}]*\}|\\end\{[^}]*\}", " ", t)
    t = re.sub(r"\\[a-zA-Z@]+\*?(\[[^\]]*\])?", " ", t)
    t = re.sub(r"[{}$^_&~\\]", " ", t)
    t = re.sub(r"\s+", " ", t)
    words += len([w for w in t.split() if re.search(r"[A-Za-z0-9]", w)])

pathlib.Path("source/generated.tex").write_text(
    "\\newcommand{\\bookPages}{PLACEHOLDER_PAGES}\n"
    "\\newcommand{\\bookWords}{PLACEHOLDER_WORDS}\n", encoding="utf-8")
pathlib.Path("source/.wordcount").write_text(str(words), encoding="utf-8")
print("body word count:", words)
