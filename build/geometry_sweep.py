#!/usr/bin/env python3
"""
Geometry and stray-marker sweep for the built book.

Checks the rendered PDF for three families of defect:

  1. text outside the text block   -- a word whose box escapes the
     margins, which means a list label, a table cell or a box body
     has overrun the measure.
  2. overlapping words             -- two words on the same baseline
     whose boxes intersect, which means two columns of a table have
     collided.
  3. stray markers in the text     -- literal markdown bold, literal
     HTML, and unbalanced braces that survived into the output.

The text block is taken from the book's own geometry constants:
  trim 6 x 9 in = 432 x 648 pt
  left margin  0.60 in = 43.2 pt        right margin 0.60 in = 43.2 pt
  top margin   0.82 in = 59.04 pt       foot          0.78 in = 56.16 pt

Usage: python3 build/geometry_sweep.py [path/to/main.pdf]
"""
import re
import subprocess
import sys
import pathlib
import xml.etree.ElementTree as ET

PAGE_W, PAGE_H = 432.0, 648.0
LEFT = 0.60 * 72
RIGHT = PAGE_W - 0.60 * 72
TOP = 0.82 * 72
BOTTOM = PAGE_H - 0.78 * 72      # bottom of the body text block
EDGE_SAFE = PAGE_H - 24.0        # nothing may come within 24 pt of the trim
OPENER_ALLOWANCE = 10.5          # raised opener titles may sit above TOP
FOLIO_Y = 600.0                  # folios live in the footer, below the body
TOLERANCE = 0.6                  # pt of horizontal slack before a pair counts as overlapping


def load_words(pdf_path):
    """Return {page_number: [word_dict, ...]} from pdftotext -bbox."""
    out = subprocess.run(
        ["pdftotext", "-bbox", str(pdf_path), "-"],
        capture_output=True, text=True, check=True).stdout
    root = ET.fromstring(out)
    ns = "{http://www.w3.org/1999/xhtml}"
    pages = []
    for page in root.iter(ns + "page"):
        words = []
        for w in page.iter(ns + "word"):
            words.append({
                "x0": float(w.get("xMin")), "x1": float(w.get("xMax")),
                "y0": float(w.get("yMin")), "y1": float(w.get("yMax")),
                "t": w.text or "",
            })
        pages.append(words)
    return pages


def outside(pages):
    """Words whose box escapes the text block.

    Three severities:
      escape   -- out horizontally, above the top margin, or within 24 pt
                  of the trim edge. Always a defect.
      footband -- below the body text block but clear of the trim. This
                  is where footnotes are set, so it is reported and
                  counted, not flagged as a defect.
    """
    escape, footband = [], []
    for pno, words in enumerate(pages, start=1):
        if pno == 1 or pno == len(pages):
            continue          # the covers are full bleed by design
        for w in words:
            if w["y0"] > FOLIO_Y:
                continue      # folio, by design
            if w["x0"] < LEFT - 0.5 or w["x1"] > RIGHT + 0.5 \
               or w["y0"] < TOP - OPENER_ALLOWANCE or w["y1"] > EDGE_SAFE:
                escape.append((pno, w))
            elif w["y0"] > BOTTOM:
                footband.append((pno, w))
    return escape, footband


def overlaps(pages):
    """Pairs of words whose boxes intersect.

    Every pair on the page is compared, not just words that share a
    rounded baseline, so two labels set a point apart vertically are
    still caught. A pair counts only when their vertical ranges
    genuinely overlap, which keeps words on adjacent lines of a
    paragraph out of the report.
    """
    hits = []
    for pno, words in enumerate(pages, start=1):
        if pno == 1 or pno == len(pages):
            continue
        live = [w for w in words if w["y0"] <= FOLIO_Y]
        for i, a in enumerate(live):
            for b in live[i + 1:]:
                # vertical intersection
                vo = min(a["y1"], b["y1"]) - max(a["y0"], b["y0"])
                if vo <= 0:
                    continue
                shorter = min(a["y1"] - a["y0"], b["y1"] - b["y0"])
                if vo < 0.5 * shorter:
                    continue
                # horizontal intersection
                ho = min(a["x1"], b["x1"]) - max(a["x0"], b["x0"])
                if ho > TOLERANCE:
                    hits.append((pno, a, b))
    return hits


def strays(pdf_path):
    """Literal markdown, literal HTML and unbalanced braces in the text."""
    txt = subprocess.run(
        ["pdftotext", "-layout", str(pdf_path), "-"],
        capture_output=True, text=True, check=True).stdout
    found = {}
    # A markdown bold marker in the printed text is always paired:
    # **bold**. A single ** is not markdown, and this book prints Python,
    # where ** is the power operator. Counting a bare ** therefore
    # reports the operator, not a leak, so the pattern requires a
    # closing pair on the same line.
    found["markdown bold **"] = len(
        re.findall(r"\*\*[^\s*][^*\n]{0,160}\*\*", txt))
    found["literal html tag"] = len(re.findall(r"</?[a-zA-Z][a-zA-Z0-9]*\s*/?>", txt))
    found["literal \\item"] = len(re.findall(r"\\item", txt))
    found["literal \\textbf"] = len(re.findall(r"\\textbf", txt))
    found["literal \\begin"] = len(re.findall(r"\\begin", txt))
    found["literal backslash-n"] = len(re.findall(r"\\n", txt))
    # brace balance, ignoring the set-builder braces that the n_eff
    # definition legitimately uses
    stripped = re.sub(r"\|\{[^{}]*\}\|", "SET", txt)
    found["brace imbalance"] = abs(stripped.count("{") - stripped.count("}"))
    return found


def main():
    pdf = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "source/main.pdf")
    pages = load_words(pdf)
    esc, foot = outside(pages)
    ovl = overlaps(pages)

    print(f"file      : {pdf}")
    print(f"pages     : {len(pages)}")
    print(f"text block: x [{LEFT:.1f}, {RIGHT:.1f}]  y [{TOP:.1f}, {BOTTOM:.1f}]")
    print()
    print(f"ESCAPED text block : {len(esc)}")
    for pno, w in esc[:40]:
        print(f"   p{pno:>4}  x [{w['x0']:7.2f},{w['x1']:7.2f}] "
              f"y [{w['y0']:7.2f},{w['y1']:7.2f}]  {w['t']!r}")
    print()
    print(f"overlapping words  : {len(ovl)}")
    for pno, a, b in ovl[:40]:
        print(f"   p{pno:>4}  {a['t']!r} [{a['x0']:.2f},{a['x1']:.2f}]"
              f"  vs  {b['t']!r} [{b['x0']:.2f},{b['x1']:.2f}]")
    print()
    print(f"foot-band words (footnotes, informational): {len(foot)}")
    if foot:
        lo = min(w["y1"] for _, w in foot)
        print(f"   lowest ink at y = {lo:.2f}  ({PAGE_H - lo:.2f} pt from the trim)")
    print()
    print("stray markers:")
    for k, v in strays(pdf).items():
        print(f"   {k:<22} {v}")
    return 0 if not esc and not ovl else 1


if __name__ == "__main__":
    sys.exit(main())
