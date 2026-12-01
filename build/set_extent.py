#!/usr/bin/env python3
"""Write the page count and word count into the colophon."""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
pages, words = sys.argv[1], int(sys.argv[2])
(ROOT / "source" / "generated.tex").write_text(
    "\\newcommand{\\bookPages}{" + pages + "}\n"
    "\\newcommand{\\bookWords}{" + format(words, ",") + "}\n", encoding="utf-8")
