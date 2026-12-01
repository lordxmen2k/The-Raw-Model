#!/usr/bin/env python3
"""Write the structural LaTeX files for The Raw Model."""
import pathlib

SRC = pathlib.Path("/workspace/ai-handbook/source")
SRC.mkdir(parents=True, exist_ok=True)

def Q(t):
    return t.replace("@@", chr(96))

MAIN = r"""\documentclass[11pt,twoside,openany]{book}

\input{preamble}

\newcommand{\fullbleed}[1]{%
  \AddToShipoutPictureBG*{%
    \AtPageLowerLeft{\includegraphics[width=\paperwidth,height=\paperheight]{#1}}}%
}

\begin{document}

% ---- COVER: page 1, full bleed -------------------------------------------
\setcounter{page}{1}
\fullbleed{../figures/cover_front.pdf}
\thispagestyle{empty}
\null
\newpage

% ---- Front matter, roman numerals ----------------------------------------
\pagestyle{plain}
\pagenumbering{roman}
\setcounter{page}{1}
\input{frontmatter}
\input{body}
\input{backmatter}

% ---- BACK COVER: final page, full bleed ----------------------------------
\clearpage
\fullbleed{../figures/cover_back.pdf}
\thispagestyle{empty}
\null
\ClearShipoutPictureBG

\end{document}
"""

BODY = r"""% =====================================================================
%  BODY — The Raw Model
%  The \part{} command lives in the first chapter file of each part.
% =====================================================================

\clearpage
\pagenumbering{arabic}
\makeatletter\@mainmattertrue\makeatother
\pagestyle{fancy}

\makeatletter
\let\rawmodel@part@normal\part
\def\part{\thispagestyle{plain}\if@twocolumn\onecolumn\@tempswatrue\else\@tempswafalse\fi\null\vfil\secdef\@part\@spart}
\makeatother

\input{chapters/ch01}   % Part 0 --- The machine and the data
\input{chapters/ch02}
\input{chapters/ch03}
\input{chapters/ch04}
\input{chapters/ch05}
"""

FRONT = r"""% =====================================================================
%  Moon Slice -> The Raw Model
%  Front matter.
% =====================================================================

% ---- Half-title ----------------------------------------------------------
\pagestyle{plain}
\clearpage
\thispagestyle{empty}
\vspace*{1.15in}
{\sffamily\fontsize{22}{26}\selectfont\color{txt}\bookTitle\par}
\vspace{10pt}
{\sffamily\fontsize{11}{14}\selectfont\color{txtdim}\bookSubtitle\par}
\vfill
{\sffamily\small\color{txtdim}\bookAuthor\par}
\vspace{6pt}
{\sffamily\small\color{txtdim}\bookImprint\par}
\clearpage

% ---- Title page ----------------------------------------------------------
\clearpage
\thispagestyle{empty}
\vspace*{0.62in}
{\sffamily\fontsize{26}{30}\selectfont\bfseries\color{txt}\bookTitle\par}
\vspace{12pt}
{\sffamily\fontsize{12}{16}\selectfont\color{accent}\bookSubtitle\par}
\vspace{22pt}
\noindent{\color{accent}\rule{\textwidth}{1.8pt}}\par
\vspace{18pt}
{\sffamily\large\color{txt}\bookAuthor\par}
\vspace{6pt}
{\sffamily\small\color{accent}One model, from raw bytes to a served endpoint,
with every listing executed\par}
\vspace{8pt}
{\sffamily\color{txtdim}\bookImprint, publisher\par}
\vspace{4pt}
{\sffamily\color{txtdim}\bookEdition\par}
\vspace{18pt}
{\sffamily\small\color{txtdim}
Facts current as of \bookFactsDate.\par}
\vfill
\clearpage

% ---- Copyright page ------------------------------------------------------
\clearpage
\thispagestyle{plain}
\noindent{\sffamily\bfseries\color{txt}\bookTitle}\par
\noindent{\sffamily\small\color{txtdim}\bookSubtitle}\par
\vspace{14pt}
\noindent\rule{\textwidth}{0.4pt}\par
\vspace{14pt}
\noindent{\color{txtdim}
Copyright \textcopyright\ \bookCopyright\ \bookAuthor. All rights reserved.\par}
\vspace{10pt}
\noindent{\color{txtdim}
\bookImprint, publisher.\par}
\vspace{4pt}
\noindent{\color{txtdim}
Edition: \bookEdition.\par}
\vspace{10pt}
\noindent{\color{txtdim}
Subject headings: Artificial intelligence; Machine learning; Natural language
processing; Neural networks; Transformers; Large language models; Computer
programming in Python; Distributed computing; Model serving; AI agents.\par}
\vspace{10pt}
\noindent{\color{txtdim}
Licence. This work is published under the Apache License, Version 2.0. The complete
licence text is available at apache.org/licenses/LICENSE-2.0. The book may be copied,
modified and redistributed, including for commercial purposes, provided that this
notice and the attribution required by the licence are retained.\par}
\vspace{10pt}
\noindent{\color{txtdim}
DOI: \bookDOI.\par}
\vspace{10pt}
\noindent{\color{txtdim}
ISBN: 978-1-0000-0000-0 (placeholder; to be assigned on publication).\par}
\vspace{10pt}
\noindent{\color{txtdim}
Source code. The sources of this book, the build scripts, the research ledger and
every listing that appears in it are published at\par
\vspace{2pt}
\noindent{\footnotesize\texttt{\bookRepository}}\par}
\vspace{10pt}
\noindent{\color{txtdim}
Attribution. This book reports on the work of others, and the reporting is the
work. The techniques it teaches are drawn from the published literature and from
the reference implementations that the field actually uses; where a claim rests
on a specific published number, the source is named in the Notes and References
and the reading list in Appendix~D is keyed to the chapter that uses it. The
measurements this book reports are its own: every listing is a file in the
repository, and the file is the file that ran.\par}
\vspace{10pt}
\noindent{\color{txtdim}
Disclaimer. This book is about engineering. It is not a claim that any particular
model, dataset or system described here is the right one for a given task, and
the cost figures attached to each chapter are measured on one machine and
stated as such. Where the book reports a number from a published run, the run is
identified; where it reports a number the book computed, the computation is in
the listing.\par}
\vspace{10pt}
\noindent{\color{txtdim}
A note on the code. Every listing in this book is printed from the file that
produced it. \texttt{build/check\_listings.py} re-runs every listing on every
build and fails the build if the output has changed, so the book and the code
cannot drift apart silently. If a listing in this book does not run, that is a
bug in the book, and the repository's build history will say so.\par}
\vspace{10pt}
\noindent{\color{txtdim}
Facts current as of \bookFactsDate. The hardware landscape, the framework
versions, the vocabulary sizes and the published training runs are all likely
to move. Anything that moves is date-stamped where it appears.\par}
\vspace{8pt}
\noindent{\color{accent}\rule{\textwidth}{0.4pt}}\par
\vspace{8pt}
\clearpage

% ---- Dedication ----------------------------------------------------------
\clearpage
\thispagestyle{empty}
\vspace*{1.6in}
{\sffamily\large\color{txtdim}
For the people who have read a paper and wanted to run it,\par}
\vspace{6pt}
{\sffamily\large\color{txtdim}
and for the people who run the cluster.\par}
\clearpage

% ---- Epigraph ------------------------------------------------------------
\clearpage
\thispagestyle{empty}
\vspace*{1.25in}
{\sffamily\itshape\fontsize{12}{17}\selectfont\color{txtdim}
@@There is no such thing as a small model. There are small models and small
runs, and the second kind does not tell you what the first kind will do.@@\par}
\vspace{14pt}
{\sffamily\small\color{txtdim}
--- the working note at the top of every training script that has ever
surprised anybody.\par}
\vspace{30pt}
{\sffamily\small\color{txtdim}
This book is about the difference between the two, and about the arithmetic
that separates them.\par}
\clearpage

% ---- Contents ------------------------------------------------------------
\clearpage
\thispagestyle{plain}
\tableofcontents
\clearpage

% ---- List of figures -----------------------------------------------------
\clearpage
\thispagestyle{plain}
\listoffigures
\clearpage

% ---- List of tables ------------------------------------------------------
\clearpage
\thispagestyle{plain}
\listoftables
\clearpage

% ---- Preface -------------------------------------------------------------
\chapter*{Preface}
\addcontentsline{toc}{chapter}{Preface}
\markboth{Preface}{Preface}

There is a particular kind of book that this one is not. It is not a tour of
the transformer architecture with pictures, and it is not a list of things
you can do with an API. It is not a survey of the field either, because a
survey is a list of things somebody else did.

It is a handbook, and the distinguishing feature of a handbook is that it is
meant to be worked through with the code running.

\begin{quote}
\textbf{The rule this book is built on.} Every listing printed here is a
file in the repository, and the file is the file that was executed. There is
no transcription step, so there is no way for the book and the code to
disagree. On every build, \texttt{build/check\_listings.py} re-runs every
listing and fails the build if its output has moved. A listing in this book
that does not run is a bug in this book.
\end{quote}

Three things this book will not do.

\textbf{It will not pretend that a laptop is a cluster.} Every chapter
opens with a box that says what it costs: the hardware tier, the wall-clock
time, and what you will have at the end. The Tier~0 path is written first
and completely, because a reader with a laptop and no GPU is the reader
with the most to gain and the fewest options. Where the frontier
technique cannot be run at Tier~0, the listing computes the scaled
configuration and says so rather than pretending.

\textbf{It will not use a forecast as evidence.} Market projections about
the size of the model market are named, attributed and labelled, and are not
relied on for anything. Every number that carries an argument is either
measured by this book's own code, printed in a published paper, or a cost
this book computed.

\textbf{It will not skip the parts that are hard.} The chapter on
automatic differentiation includes three bugs the first run of its listing
found, because the listing is the file that ran and the file that ran had
them. The chapter on tokenizers reports a round trip that works and a
vocabulary that is too small to be useful, because both are true.

\begin{quote}
\textbf{The claim the book makes.} You can build a language model from
nothing but data, on hardware you can rent, and take it all the way to an
endpoint that something else can call. The distance between the two halves
of that sentence is a set of arithmetic decisions, and most of them are
published.
\end{quote}

The book is in five parts. Part~0 is the machine and the data: what a corpus
is, what a tensor is, how a gradient is computed, how tokens are made, and
what a loss means. Part~I is the model and the run: attention, the block,
the training loop, stability, optimisers, schedules, precision, parallelism,
the economics, scaling decisions, and data at scale. Part~II is making the
model useful: mid-training, supervised fine-tuning, preference
optimisation, reinforcement learning with verifiable rewards, distillation,
and agentic post-training. Part~III is compressing and serving:
quantisation, llama.cpp, serving at scale, speculative decoding, and
evaluation. Part~IV is using it: a chat interface, retrieval, tools and the
agent loop, an API, and the operational questions that follow.

Read Part~0 in order. It is short, it is the foundation, and everything
after it assumes it.

% ---- How to Use This Book -------------------------------------------------
\chapter*{How to Use This Book}
\addcontentsline{toc}{chapter}{How to Use This Book}
\markboth{How to Use This Book}{How to Use This Book}

\begin{description}[style=nextline,leftmargin=0pt,labelwidth=0pt,
labelsep=0pt,font=\sffamily\bfseries\small,itemsep=6pt]

\item[\textbf{If you have never written a model.}]
Part~0, in order, with the code running. It is five chapters and you can
finish it in an afternoon on a laptop.

\item[\textbf{If you have trained models and want the frontier.}]
Part~II and Part~III, and the economics half of Part~I. The frontier
techniques are the ones that change a run's cost or its ceiling rather
than the ones that are merely newer.

\item[\textbf{If you are deploying, not training.}]
Part~III and Part~IV. You can skip Part~I and Part~II entirely.

\item[\textbf{If you are coming from an API.}]
Part~IV first, then Part~III. The chapters on serving assume you want to
serve a model you made rather than one you downloaded.

\item[\textbf{If you want the reference material.}]
Appendix~A for hardware and cost, Appendix~B for the incident index,
Appendix~C for the checklists, Appendix~D for the reading list keyed by
chapter, and Appendix~E for every listing with its file path and its
verified output.
\end{description}
"""

(SRC / "main.tex").write_text(MAIN, encoding="utf-8")
(SRC / "body.tex").write_text(BODY, encoding="utf-8")
(SRC / "frontmatter.tex").write_text(Q(FRONT), encoding="utf-8")
print("wrote main.tex, body.tex, frontmatter.tex")
