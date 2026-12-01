#!/usr/bin/env python3
"""
Cover plates for "The Raw Model".

Style: blueprint / technical drawing. Drawn at random from the fixed
fourteen-item house pool with seed 2123145689755565199, the first draw.
The one permitted redraw was cyberpunk neon (seed 2827108244227858046),
which was rejected because that idiom is already used in this set and has
already been rejected once. Both draws are recorded in
build/cover_draw.json.

The house palette is a dark instrument panel, so the drawing is a working
drawing on a dark sheet rather than a white blueprint: the ground is the
ink ground, the construction grid is the house grid, and the annotation
is in the phosphor accent with one amber rule for the dimension that
matters.

The subject of the drawing is the book's own arc, dimensioned end to end:
bytes, tokens, weights, a quantised file, an endpoint.

Output: 300 DPI PNG at 6 x 9 inches.
"""
import math
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

HERE = pathlib.Path(__file__).resolve().parent
FIG = HERE.parent / "figures"
FIG.mkdir(parents=True, exist_ok=True)

PAPER = "#0C1016"
GRID = "#1A222C"
INK = "#8FD6C0"
INK2 = "#4C7D70"
ACCENT = "#E0A458"

W_IN, H_IN = 6.0, 9.0
DPI = 300


def sheet():
    fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI)
    fig.patch.set_facecolor(PAPER)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W_IN)
    ax.set_ylim(0, H_IN)
    ax.axis("off")
    fig.add_artist(Rectangle((-0.05, -0.05), 1.10, 1.10,
                              transform=fig.transFigure, facecolor=PAPER,
                              edgecolor="none", zorder=-10))
    return fig, ax


def rule(ax, x0, y0, x1, y1, w=0.6, c=INK, ls="-"):
    ax.plot([x0, x1], [y0, y1], color=c, linewidth=w, linestyle=ls, zorder=3)


def label(ax, x, y, text, size=5.4, c=INK, ha="left", va="center",
          family="DejaVu Sans Mono", weight="normal", rot=0):
    ax.text(x, y, text, fontsize=size, color=c, ha=ha, va=va,
            family=family, zorder=5, fontweight=weight, rotation=rot)


def construction_grid(ax):
    for i in range(1, 24):
        rule(ax, i * 0.25, 0, i * 0.25, H_IN, 0.25, GRID)
    for j in range(1, 36):
        rule(ax, 0, j * 0.25, W_IN, j * 0.25, 0.25, GRID)


def dim_line(ax, x0, x1, y, text, c=ACCENT):
    """A dimension line with end ticks and a caption."""
    rule(ax, x0, y, x1, y, 0.7, c)
    for x in (x0, x1):
        rule(ax, x, y - 0.10, x, y + 0.10, 0.7, c)
    label(ax, (x0 + x1) / 2, y + 0.20, text, size=5.0, c=c, ha="center")


def arrow(ax, x0, x1, y, c=INK):
    rule(ax, x0, y, x1 - 0.10, y, 0.9, c)
    ax.add_patch(plt.Polygon([[x1, y], [x1 - 0.14, y + 0.07],
                              [x1 - 0.14, y - 0.07]], closed=True,
                             facecolor=c, edgecolor="none", zorder=4))


def crop_marks(ax):
    for x, sx in ((0.18, 1), (W_IN - 0.18, -1)):
        for y, sy in ((0.18, 1), (H_IN - 0.18, -1)):
            rule(ax, x, y, x + sx * 0.22, y, 0.6, INK2)
            rule(ax, x, y, x, y + sy * 0.22, 0.6, INK2)


STAGES = [
    ("RAW BYTES", "utf-8"),
    ("TOKENS", "bpe"),
    ("WEIGHTS", "fp32"),
    ("GGUF", "q4"),
    ("ENDPOINT", "http"),
]


def front():
    fig, ax = sheet()
    construction_grid(ax)

    # The plate occupies the upper half of the sheet; the cover typography
    # is set below 4.30 in, and nothing on the plate may cross that line.
    x0, x1 = 0.72, 5.28
    n = len(STAGES)
    w = (x1 - x0) / n

    # sheet header
    label(ax, 0.72, 8.48, "SHEET 1 OF 1", size=5.6, c=INK2)
    label(ax, 0.72, 8.20, "DRAWING: A LANGUAGE MODEL, BUILT FROM NOTHING",
          size=5.6, c=INK)
    rule(ax, 0.72, 8.02, 5.28, 8.02, 0.5, INK2)

    # the dimension over the arc
    dim_line(ax, x0, x1, 7.45, "THE WHOLE ARC, ONE MODEL")

    # five stations along the centreline
    y = 6.45
    for i, (name, sub) in enumerate(STAGES):
        cx = x0 + w * (i + 0.5)
        bw = w - 0.30
        ax.add_patch(Rectangle((cx - bw / 2, y - 0.52), bw, 1.04,
                               facecolor="#151D27", edgecolor=INK,
                               linewidth=0.9, zorder=4))
        label(ax, cx, y + 0.12, name, size=5.6, c=INK, ha="center")
        label(ax, cx, y - 0.16, sub, size=5.0, c=INK2, ha="center")
        if i < n - 1:
            arrow(ax, cx + bw / 2 + 0.04, cx + w - 0.12, y)

    # the drawing title block
    bx, by, bw, bh = 0.72, 4.58, 4.56, 1.12
    ax.add_patch(Rectangle((bx, by), bw, bh, facecolor="none",
                           edgecolor=INK, linewidth=1.0, zorder=4))
    rule(ax, bx, by + bh * 0.68, bx + bw, by + bh * 0.68, 0.6, INK)
    rule(ax, bx, by + bh * 0.34, bx + bw, by + bh * 0.34, 0.6, INK)
    rule(ax, bx + bw * 0.38, by, bx + bw * 0.38, by + bh, 0.6, INK)
    label(ax, bx + 0.08, by + bh * 0.84, "SUBJECT", size=4.6, c=INK2)
    label(ax, bx + 0.08, by + bh * 0.51, "SCALE", size=4.6, c=INK2)
    label(ax, bx + 0.08, by + bh * 0.17, "TOLERANCE", size=4.6, c=INK2)
    label(ax, bx + bw * 0.38 + 0.08, by + bh * 0.84, "THE RAW MODEL", size=5.4, c=INK)
    label(ax, bx + bw * 0.38 + 0.08, by + bh * 0.51, "TIER 0 -> TIER 3",
          size=5.4, c=ACCENT)
    label(ax, bx + bw * 0.38 + 0.08, by + bh * 0.17, "EVERY LISTING EXECUTED",
          size=5.4, c=INK)

    crop_marks(ax)

    fig.savefig(FIG / "cover_front_art.png", dpi=DPI, facecolor=PAPER)
    plt.close(fig)
    print("wrote cover_front_art.png")


def back():
    fig, ax = sheet()
    construction_grid(ax)

    # The back plate occupies the upper half; the blurb is set below
    # 3.30 in and nothing on the plate may cross that line.
    x0, x1 = 1.05, 4.95
    n = len(STAGES)
    w = (x1 - x0) / n

    label(ax, 0.72, 8.48, "SHEET 1 OF 1", size=5.6, c=INK2)
    label(ax, 0.72, 8.20, "DRAWING: WHAT EACH CHAPTER COSTS",
          size=5.6, c=INK)
    rule(ax, 0.72, 8.02, 5.28, 8.02, 0.5, INK2)

    dim_line(ax, x0, x1, 7.45, "BYTES TO ENDPOINT")

    y = 6.55
    for i, (name, sub) in enumerate(STAGES):
        cx = x0 + w * (i + 0.5)
        bw = w - 0.24
        ax.add_patch(Rectangle((cx - bw / 2, y - 0.40), bw, 0.80,
                               facecolor="#151D27", edgecolor=INK,
                               linewidth=0.8, zorder=4))
        label(ax, cx, y + 0.08, name, size=4.8, c=INK, ha="center")
        label(ax, cx, y - 0.20, sub, size=4.4, c=INK2, ha="center")
        if i < n - 1:
            arrow(ax, cx + bw / 2 + 0.03, cx + w - 0.10, y, INK2)

    # the cost ladder: a tier is a height and a wall-clock time
    tiers = [("TIER 0", "LAPTOP CPU", "MINUTES", 0.30),
             ("TIER 1", "ONE GPU", "HOURS", 0.62),
             ("TIER 2", "NODE", "DAYS", 0.86),
             ("TIER 3", "CLUSTER", "WEEKS", 1.00)]
    base = 3.92
    for i, (t, hw, wall, frac) in enumerate(tiers):
        bx = 1.05 + i * 0.98
        bw = 0.80
        h = 1.30 * frac
        ax.add_patch(Rectangle((bx, base), bw, h, facecolor=ACCENT,
                               alpha=0.22 + 0.18 * frac, edgecolor=INK,
                               linewidth=0.7, zorder=3))
        label(ax, bx + bw / 2, base + h + 0.16, t, size=5.0, c=INK, ha="center")
        label(ax, bx + bw / 2, base + h + 0.02, hw, size=4.3, c=INK2, ha="center")
        label(ax, bx + bw / 2, base - 0.18, wall, size=4.6, c=ACCENT, ha="center")
    rule(ax, 0.95, base, 5.05, base, 0.7, INK)

    crop_marks(ax)

    fig.savefig(FIG / "cover_back_art.png", dpi=DPI, facecolor=PAPER)
    plt.close(fig)
    print("wrote cover_back_art.png")


if __name__ == "__main__":
    front()
    back()
