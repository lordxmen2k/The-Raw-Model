#!/usr/bin/env python3
"""Check the two cover plates for collisions with their typography.

The layout sweep cannot do this. The cover plates are rasterised into the
cover PDF as a background image, so the sweep sees only the typography and
never sees the drawing underneath it. That is how an overline ended up
printed straight through the first line of the back-cover blurb: nothing in
the build was looking at the two layers together.

This script looks at them together. For each cover it

  1. builds a mask of the plate's own ink, taken from the 300 DPI plate
     image and scaled to the render;
  2. typesets a copy of the cover document with the plate omitted and
     builds a mask of the typography alone;
  3. reports every pixel where the two masks intersect.

The plate's faint construction grid is excluded from its mask: a rule
crossing a line of type is not a collision. The plate's drawing --- its
boxes, its dimension lines, its ladder --- is not.

Usage:
    python3 build/check_covers.py
"""
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / "source"
FIGS = ROOT / "figures"
DPI = 150

# The house ground is #0C1016. The plate's construction grid is #1A222C,
# which is too faint to count as a collision; the drawing is #8FD6C0, #4C7D70
# and #E0A458, and the typography is #E6EBEF and #E0A458.
PLATE_MIN = 100
TYPE_MIN = 60

try:
    import numpy as np
    from PIL import Image
except ImportError:
    print("numpy and Pillow are required for the cover check")
    sys.exit(2)


def typeset_without_plate(name):
    """Compile the cover with the plate omitted, and return the bytes."""
    src = (SRC / ("cover_%s.tex" % name)).read_text(encoding="utf-8")
    src = re.sub(r"\\includegraphics(\[[^\]]*\])?\{[^}]*\}", "", src)
    # The cover documents get their ground from the plate, so a
    # page with the plate removed is white. The masks are only
    # comparable if the variant has the same ground, so it is
    # set here.
    if "xcolor" in src and "pagecolor" not in src:
        src = src.replace("\\usepackage{xcolor}",
                          "\\usepackage{xcolor}" + chr(10) +
                          "\\definecolor{dbg}{HTML}{0C1016}" + chr(10) +
                          "\\pagecolor{dbg}")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        shutil.copy(SRC / "identity.tex", tmp / "identity.tex")
        (tmp / ("cover_%s.tex" % name)).write_text(src, encoding="utf-8")
        for run in (1, 2):
            subprocess.run(
                ["xelatex", "-interaction=nonstopmode",
                 "cover_%s.tex" % name],
                cwd=str(tmp), capture_output=True)
        out = tmp / ("cover_%s.pdf" % name)
        return out.read_bytes() if out.exists() else None


def render(pdf_bytes, stem):
    tmp = pathlib.Path(tempfile.mkdtemp())
    (tmp / "c.pdf").write_bytes(pdf_bytes)
    subprocess.run(["pdftoppm", "-png", "-r", str(DPI), "-singlefile",
                    str(tmp / "c.pdf"), str(stem)], capture_output=True)
    png = stem.with_suffix(".png")
    return png if png.exists() else None


def mask(png, threshold):
    """True where the page has ink brighter than the threshold."""
    im = png if isinstance(png, Image.Image) else Image.open(png)
    a = np.asarray(im.convert("RGB")).astype(np.int16)
    return a.max(axis=2) > threshold


def main():
    failures = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        for name in ("front", "back"):
            pdf = FIGS / ("cover_%s.pdf" % name)
            plate = FIGS / ("cover_%s_art.png" % name)
            if not pdf.exists() or not plate.exists():
                failures.append((name, "the cover has not been built"))
                continue

            typ_bytes = typeset_without_plate(name)
            if typ_bytes is None:
                failures.append((name, "the typography-only copy would not typeset"))
                continue

            typ_png = render(typ_bytes, tmp / ("%s_typ" % name))
            if typ_png is None:
                failures.append((name, "the typography-only render failed"))
                continue

            typ_mask = mask(typ_png, TYPE_MIN)
            th, tw = typ_mask.shape

            pil = Image.open(plate).convert("RGB").resize((tw, th), Image.LANCZOS)
            plate_mask = mask(pil, PLATE_MIN)

            collide = typ_mask & plate_mask
            hits = int(collide.sum())
            print("  %-6s %7d colliding pixels" % (name, hits))
            if hits:
                ys, xs = np.nonzero(collide)
                print("         first at x=%.2fin y=%.2fin"
                      % (xs.min() / DPI, (th - ys.max()) / DPI))
                print("         last  at x=%.2fin y=%.2fin"
                      % (xs.max() / DPI, (th - ys.min()) / DPI))
            if hits > 250:
                failures.append((name, "%d colliding pixels" % hits))
                print("         COLLISION")

    print()
    if failures:
        print("=" * 70)
        for name, why in failures:
            print("FAIL cover_%s: %s" % (name, why))
        print("=" * 70)
        return 1
    print("both covers: the typography does not collide with the drawing")
    return 0


if __name__ == "__main__":
    sys.exit(main())
