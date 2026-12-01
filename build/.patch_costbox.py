#!/usr/bin/env python3
import pathlib
p = pathlib.Path("/workspace/ai-handbook/source/preamble.tex")
t = p.read_text(encoding="utf-8")
anchor = "% ---- Cross-reference helpers --------------------------------------------"
if "costbox" not in t:
    block = r"""% ---- The cost box --------------------------------------------------------
%  Every chapter opens with one. It is the book's central device: what
%  tier the chapter belongs to, what it costs in wall-clock time and in
%  money, and what the reader has at the end of it.
\newtcolorbox{costbox}[1]{enhanced, breakable, colback=panel,
  colframe=accentdim, boxrule=0.5pt, leftrule=2.6pt, arc=0pt, outer arc=0pt,
  left=10pt, right=9pt, top=8pt, bottom=8pt,
  fonttitle=\ttfamily\bfseries\fontsize{8.2}{10}\selectfont, coltitle=accent,
  colbacktitle=panel, coltext=txt, title={#1}, before skip=12pt, after skip=12pt}

% ---- Cross-reference helpers --------------------------------------------"""
    assert anchor in t
    t = t.replace(anchor, block, 1)
    p.write_text(t, encoding="utf-8")
    print("costbox added")
else:
    print("costbox already present")
