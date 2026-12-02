# The Raw Model

**A Handbook for Building Language Models From Bytes to Endpoints**

Gerald Enrique Nelson Mc Kenzie · Tico Internet LLC · 2026 First Edition
DOI `10.5281/zenodo.24725009` · Apache License 2.0

Facts current as of 1 December 2026, 15:00 UTC.

---

## What this book is

One model, built in public, from a raw corpus to a served endpoint — with
every listing in the book executed before it was printed, and every chapter
labelled with what it costs in hardware, wall-clock time and money.

Three tracks on one spine:

- **Tier 0 — the laptop.** NumPy before PyTorch. A corpus, a tokenizer, a
  gradient computed by hand, a byte-pair encoder, a loss function, and a
  few million parameters on two CPU cores.
- **Tier 1 — the workstation.** PyTorch, attention checked against the
  framework, a real transformer, and a training loop that produces a falling
  loss and a measurable tokens-per-second figure.
- **Tier 2 and Tier 3 — the node and the cluster.** Parallelism, precision,
  Muon, GRPO and RLVR, distillation, quantisation, llama.cpp, serving, the
  agent loop and the API layer.

## The rule

**Every listing printed in the book is a file in the repository, and the file
is the file that was executed.** There is no transcription step. On every
build, `build/check_listings.py` re-runs every listing and fails the
build if its output has moved.

## Layout

```
source/            the book's LaTeX source
  identity.tex     the standing identity: title, author, imprint, DOI
  preamble.tex     the house preamble: palette, type, page furniture
  main.tex         the master file
  frontmatter.tex  half-title, title page, copyright, epigraph, TOC
  body.tex         the part structure
  chapters/        ch01 to ch22
  backmatter.tex   what's next, glossary, references, index, colophon
  cover_front.tex  the front cover, typeset standalone
  cover_back.tex   the back cover, typeset standalone
code/              every listing in the book
  part0/           Part I  --- the machine and the data
  part1/           Part II --- the model and the run
  part2/           Part III --- making it useful
  part3/           Part IV --- compressing and serving
  part4/           Part V  --- using it
  _ref.py          the shared module: the training recipe, the serving
                   model with its cache, the BM25 index, the chat data
  data/            the frozen corpus mixture
  expected/        the recorded output of every listing
build/             the build scripts
  check_env.py       the toolchain check, run first
  check_listings.py  THE GATE: runs every listing, compares the output
  check_covers.py    the cover collision check: plate ink against type
  make_corpus.py     rebuilds the corpus (a maintenance task, not a build step)
  wordcount.py       the word count for the colophon
  set_extent.py      the page count for the colophon
  make_cover_art.py  the cover plates, at 300 DPI
  make_covers.sh     the cover build
  mark_index.py      the index marks
  geometry_sweep.py  the layout sweep
build.sh           the book build
figures/           the generated cover plates
research/          the research record
  DISCOVERY.md     the demand and gap assessment
  PLAN.md          the research plan and the decision log
output/            the finished PDF
```

## Building it

```sh
./build.sh              # corpus check, listing gate, typeset, colophon
./build/make_covers.sh  # the cover plates and the two cover documents
python3 build/mark_index.py && ./build.sh   # after editing the chapters
```

The build needs XeLaTeX, `makeindex`, Python 3 with NumPy and PyTorch, and
the fonts in `fonts/`. It reads the page count, injects it into the
colophon, rebuilds, and fails loudly if the count will not settle.

## Verifying it

```sh
cd source
grep -c '^!' main.log                # errors: 0
grep -c 'Missing character' main.log # 0
grep -c 'Overfull' main.log          # 0
grep -c 'Warning' main.log           # 0
cd ..
python3 build/geometry_sweep.py      # escaped, overlaps, stray markers: 0
python3 build/check_listings.py      # every listing reproduces its output
```

## Licence

Apache License 2.0. The complete text is at
apache.org/licenses/LICENSE-2.0.- **Tier 2 and 3 - the node and the cluster.** The techniques that need
  one, and the ones that are cited rather than re-derived: GRPO and RLVR,
  quantisation, the GGUF container, the serving loop, speculative decoding,
  distillation, retrieval, the agent loop and the API layer.el

**A Handbook for Building Language Models From Bytes to Endpoints**

Gerald Enrique Nelson Mc Kenzie · Tico Internet LLC · 2026 First Edition
DOI `10.5281/zenodo.24725009` · Apache License 2.0

Facts current as of 1 December 2026, 15:00 UTC.

---

## What this book is

One model, built in public, from a raw corpus to a served endpoint — with
every listing in the book executed before it was printed, and every chapter
labelled with what it costs in hardware, wall-clock time and money.

Three tracks on one spine:

- **Tier 0 — the laptop.** NumPy before PyTorch. A corpus, a tokenizer, a
  gradient computed by hand, a byte-pair encoder, a loss function, and a
  few million parameters on two CPU cores.
- **Tier 1 — the workstation.** PyTorch, attention checked against the
  framework, a real transformer, and a training loop that produces a falling
  loss and a measurable tokens-per-second figure.
- **Tier 2 and Tier 3 — the node and the cluster.** Parallelism, precision,
  Muon, GRPO and RLVR, distillation, quantisation, llama.cpp, serving, the
  agent loop and the API layer.

## The rule

**Every listing printed in the book is a file in the repository, and the file
is the file that was executed.** There is no transcription step. On every
build, `build/check_listings.py` re-runs every listing and fails the
build if its output has moved.

## Layout

```
source/            the book's LaTeX source
  identity.tex     the standing identity: title, author, imprint, DOI
  preamble.tex     the house preamble: palette, type, page furniture
  main.tex         the master file
  frontmatter.tex  half-title, title page, copyright, epigraph, TOC
  body.tex         the part structure
  chapters/        ch01 to ch22
  backmatter.tex   what's next, glossary, references, index, colophon
  cover_front.tex  the front cover, typeset standalone
  cover_back.tex   the back cover, typeset standalone
code/              every listing in the book
  part0/           Part I  --- the machine and the data
  part1/           Part II --- the model and the run
  part2/           Part III --- making it useful
  part3/           Part IV --- compressing and serving
  part4/           Part V  --- using it
  _ref.py          the shared module: the training recipe, the serving
                   model with its cache, the BM25 index, the chat data
  data/            the frozen corpus mixture
  expected/        the recorded output of every listing
build/             the build scripts
  check_env.py       the toolchain check, run first
  check_listings.py  THE GATE: runs every listing, compares the output
  check_covers.py    the cover collision check: plate ink against type
  make_corpus.py     rebuilds the corpus (a maintenance task, not a build step)
  wordcount.py       the word count for the colophon
  set_extent.py      the page count for the colophon
  make_cover_art.py  the cover plates, at 300 DPI
  make_covers.sh     the cover build
  mark_index.py      the index marks
  geometry_sweep.py  the layout sweep
build.sh           the book build
figures/           the generated cover plates
research/          the research record
  DISCOVERY.md     the demand and gap assessment
  PLAN.md          the research plan and the decision log
output/            the finished PDF
```

## Building it

```sh
./build.sh              # corpus check, listing gate, typeset, colophon
./build/make_covers.sh  # the cover plates and the two cover documents
python3 build/mark_index.py && ./build.sh   # after editing the chapters
```

The build needs XeLaTeX, `makeindex`, Python 3 with NumPy and PyTorch, and
the fonts in `fonts/`. It reads the page count, injects it into the
colophon, rebuilds, and fails loudly if the count will not settle.

## Verifying it

```sh
cd source
grep -c '^!' main.log                # errors: 0
grep -c 'Missing character' main.log # 0
grep -c 'Overfull' main.log          # 0
grep -c 'Warning' main.log           # 0
cd ..
python3 build/geometry_sweep.py      # escaped, overlaps, stray markers: 0
python3 build/check_listings.py      # every listing reproduces its output
```

## Licence

Apache License 2.0. The complete text is at
apache.org/licenses/LICENSE-2.0.
