#!/usr/bin/env python3
"""Add the listing machinery to the preamble.

The rule of this book is that the listing printed in the book is the file
that was executed. That is enforced here: \codelisting reads the file
directly from code/ with \VerbatimInput, and \codeoutput reads the captured
stdout from code/expected/. There is no transcription step, so there is no
way for the book and the code to drift apart.
"""
import pathlib

p = pathlib.Path("/workspace/ai-handbook/source/preamble.tex")
t = p.read_text(encoding="utf-8")

anchor = """% ---- Cross-reference helpers --------------------------------------------"""
assert anchor in t

block = r"""% ---- Listings -------------------------------------------------------------
%  A listing in the book is the file that ran. \VerbatimInput reads it
%  from disk, so the book cannot drift from the code. \codeoutput reads
%  the captured stdout from code/expected/, which build/check_listings.py
%  writes and build.sh verifies on every build.
%
%  fvextra's Verbatim environment accepts \VerbatimInput in its body; the
%  path is resolved relative to the directory of the file being compiled.
\newcommand{\codelisting}[1]{%
\begin{Verbatim}[fontsize=\footnotesize,breaklines=true,breakanywhere=true,
  breaksymbolleft={},breaksymbolright={},baselinestretch=1.0,
  numbers=left,numbersep=8pt,xleftmargin=22pt,frame=none]
\VerbatimInput{#1}
\end{Verbatim}}
\newcommand{\codeoutput}[1]{%
\begin{Verbatim}[fontsize=\scriptsize,breaklines=true,breakanywhere=true,
  breaksymbolleft={},breaksymbolright={},baselinestretch=1.0,
  numbers=none,xleftmargin=4pt,frame=none]
\VerbatimInput{#1}
\end{Verbatim}}

% ---- Cross-reference helpers --------------------------------------------"""

t = t.replace(anchor, block, 1)
p.write_text(t, encoding="utf-8")
print("listing machinery added")
