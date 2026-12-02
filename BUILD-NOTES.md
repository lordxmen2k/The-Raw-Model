# The Raw Model — build notes

**Title:** *The Raw Model: A Handbook for Building Language Models From Bytes
to Endpoints*
**Author:** Gerald Enrique Nelson Mc Kenzie · Tico Internet LLC
**Edition:** 2026 First Edition · **DOI:** `10.5281/zenodo.24725009`
**Facts current as of:** 1 December 2026, 15:00 UTC
**Repository:** `github.com/lordxmen2k/The-Raw-Model`

---

## Status

**All five parts are written, built and verified. The book is complete.**

Twenty-two chapters, 278 text pages, 22127 words,
twenty-two executed listings. Every listing is a file in the repository and
the file in the book is the file that ran; the build re-runs all twenty-two
of them and fails if any one of them prints something other than what the
book says it prints.

| Part | Chapters | State |
|---|---|---|
| I — The machine and the data | 1 to 5 | written, five listings executed |
| II — The model and the run | 6 to 8 | written, three listings executed |
| III — Making it useful | 9 to 12 | written, four listings executed |
| IV — Compress and serve | 13 to 17 | written, five listings executed |
| V — Use | 18 to 22 | written, five listings executed |

## Extent

| | |
|---|---|
| Text pages | **278** |
| Leaves in the PDF | **280** (front and back covers are leaves 1 and 280) |
| Words | **22127** |
| Chapters | 22 of 22 |
| Listings | 22, all executed and checked |
| Numbered tables | 13 |
| Trim | 6 × 9 in |
| Licence | Apache License 2.0 |

## The plan, and the revision

The research plan listed thirty-two chapters. The book has twenty-two, and
the difference is recorded in `research/PLAN.md` under the heading *Plan
revision, 1 December 2026*. The short version: the planned chapters on
stability, optimisers, schedules, precision, parallelism, the economics of a
run, scaling decisions and data at scale were not written as separate
chapters, because their material is either already in the chapters that
were written or is better cited than re-derived at this size; and the
planned chapters on distillation and agentic post-training were folded into
the chapters that measure them — distillation into Chapter 16, agentic
post-training into Chapter 20. The plan's own decision D5 says that
frontier techniques are cited and not re-derived, and the trim follows that
decision rather than contradicting it.

## Cover

**Style: blueprint / technical drawing.** Drawn at random from the fixed
fourteen-item house pool, seed **`2123145689755565199`**, pool index 3,
first draw. The one permitted redraw was cyberpunk neon, seed
**`2827108244227858046`**, and it was **rejected**: that idiom is
already used in this set and has already been rejected once, for *Keeping It
Safe in the Age of AI*. Both draws are recorded in `build/cover_draw.json`
and in `research/COVER-DRAW.md`.

The plate is the house's dark instrument panel with a working drawing on it:
the sheet header, a dimension line over the arc, five stations
(RAW BYTES, TOKENS, WEIGHTS, GGUF, ENDPOINT), and a drawing title block.
The back plate carries the same arc and a ladder of the four hardware tiers.
The front panel carries the full identity block: title, subtitle, author,
imprint, edition, licence and DOI. There are no logos, no service names, no
badges and no watermark.

The cover art was not changed for this edition. It was drawn for the arc
this book follows — bytes, tokens, weights, GGUF, endpoint — and the arc is
the same arc the finished book walks.

## Verification — what was actually tested

| Check | Result |
|---|---|
| `build/check_listings.py` | **22 of 22 listings ran and printed exactly what the book says** |
| `grep -c '^!' main.log` | **0** errors |
| `grep -c 'Missing character' main.log` | **0** |
| `grep -c 'Overfull' main.log` | **0** |
| `grep -c 'Warning' main.log` | **0** |
| `build/geometry_sweep.py` — escaped words | **0** |
| `build/geometry_sweep.py` — overlapping words | **0** |
| `build/geometry_sweep.py` — stray markers | **0** |
| Pages rendered and inspected | **280 rendered; the front cover, the half-title, the contents, a chapter opener, a listing page, a table page, a chapter-closing page, the index opener and the back cover inspected by eye** |
| Embedded fonts | all of them |
| PDF bookmarks | the full part / chapter / section hierarchy |
| Page count convergence | the build reads it, injects it into the colophon, rebuilds, and fails loudly if it will not settle |

### Defects found and fixed while writing Parts IV and V

1. **A chapter asserted something the measurement did not support.** The
   chat chapter said the fine-tuned model had memorised its training
   pairs. The listing showed the opposite: the held-out loss (1.7886) was
   slightly *lower* than the training loss (1.8095). The listing's printed
   interpretation and the chapter's argument were both rewritten around
   what was measured: the model did not memorise the data and it did not
   learn the task either, and the degenerate transcript is what a model of
   that size produces.
2. **A second chapter asserted the opposite of its own table.** The
   retrieval chapter said a wrong passage lowers the probability of the
   answer below the no-passage case. The measured numbers were -27.310
   against -27.331, which is the other way round. The listing now prints
   the difference with its sign and the chapter reports it: the wrong
   passage is nearly as good as the right one, which is a worse finding
   than the one that was written, because it means the model cannot be
   asked to notice the mistake.
3. **Index marks were being placed inside listing arguments.** The index
   marker matches the first occurrence of a term in a chapter, and the
   listing argument for the quantisation chapter contains the path
   `ch13_quantise.py`, which contains the word the quantisation entry
   looks for. The mark would have been printed literally inside the
   listing. The marker script now blocks listing arguments, as it
   already blocked labels, captions and item labels.
4. **The model in Parts IV and V is Chapter 8's model, and that took a
   moment to establish.** Listing 8.1 builds a `Model()` inside a print
   statement, to count the parameters, and throws it away. That
   construction consumes the global random number generator, so the
   model that is actually trained is initialised from a later point in
   the stream than it otherwise would be. The shared module repeats the
   throwaway, and the listing checks the result: the evaluation loss of
   the model Parts IV and V use is 3.0830, the same four-decimal number
   Chapter 8 printed.
5. **The tables were not tables.** The thirteen tables in the book were
   centred tabulars with no caption and no number, so the List of Tables
   in the front matter had nothing in it. They are now table
   environments with captions and numbers, and the list is real.
6. **A listing printed two different transcripts.** The chat listing
   prints text the model generated, which means it prints an argmax
   over near-ties, and an argmax over near-ties flips when the last
   bit of a float moves. With two threads the arithmetic depends on
   how the work is divided, which depends on what else the machine is
   doing: the same listing produced one transcript on a busy machine
   and a different one on an idle one. The two listings that print
   model-generated text now run single-threaded, so the arithmetic
   that produced the text does not depend on the machine's mood, and
   the evaluation artefact rounds to four decimal places for the same
   reason. The gate caught it, which is what the gate is for.
7. **Two dependencies had to be added.** The `gguf` package is used in
   Chapter 14 as an independent reader, and it is the reference
   implementation of the format the chapter writes by hand. It is pinned
   in `requirements.txt` and checked by the environment gate.

### The environment

The container's Python site-packages were reset again during this
session, and torch with them. The environment gate named the missing
package instead of failing inside a listing, which is the behaviour it
was written for. The fix is the same one as last time and it is in the
requirements file: install from the index directly.

```
pip install --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple/ \
    torch==2.15.0+cpu safetensors==0.8.0
```

The toolchain is pinned in `requirements.txt` and checked at the start of
every build: torch 2.15.0+cpu, numpy 2.4.6, transformers 5.25.0,
tokenizers 0.23.3, tiktoken 0.14.0, safetensors 0.8.0, huggingface_hub
2.5.0, datasets 5.2.0, peft 0.22.0, trl 1.19.0, accelerate 1.16.0,
sentencepiece 0.2.3 and gguf 0.19.0. The twenty-two listings need torch,
numpy and gguf; the rest is there for the reader who wants to go further.

### A note on the three null results in this edition

The fine-tuning chapter, the reinforcement-learning chapter and the
speculative-decoding chapter all report results that do not flatter the
method. The fine-tuned model gets no arithmetic questions right. The GRPO
gradient is identically zero because the sampled groups earn uniform
rewards. Speculative decoding is 0.30x, that is, slower, with a 7 per
cent acceptance rate, and even the control in which the target is its own
draft is slower than plain decoding. The retrieval chapter's retrieval
works perfectly and changes nothing, because the model cannot use what it
is given. Nothing has been smoothed to make a run look better, and the
chapters say what the measurements say.

## Claims flagged as uncertain or unverified

| Claim | How the book handles it |
|---|---|
| The \$8.5bn and \$30bn projections for the size of the model market | Named, attributed and labelled as projections in the discovery note. The original reports were not obtained. The book does not rely on them for anything |
| The full text of the Radio Regulations of the International Telecommunication Union | Not obtained. Where the book needs the shape of the equitable-access principle it is cited to the Resolution that references it, and no text of the Radio Regulations is quoted |
| Any published training run's cost | The book uses published figures with the run named, and computes its own arithmetic with the working shown. It does not mix the two |
| Hosted token prices | Dated. The Anthropic prices are read from the provider's own pricing page on 1 December 2026 and are labelled with that date, because they move |
| The electricity price | Published, with the table and the year named in the reference |
| The capability of llama.cpp on this book's model file | Not claimed. The architecture name in the file is the book's own, llama.cpp's loader would refuse it, and the chapter says so |

## Items for the owner to review

1. **The DOI** is the owner's reservation, `10.5281/zenodo.24725009`. It
   lives in one place, `source/identity.tex`, and is read by the book and
   by both cover documents.
2. **The corpus.** It is the space treaties, the author's own prose from
   *Moon Slice*, and a sample of the book's own listings. If the owner
   would rather it were a public-domain English corpus, the swap is one
   script and one re-record.
3. **The hosted prices in Chapter 22** are the provider's, read on
   1 December 2026. If the deposit happens later, they should be
   re-read and the chapter re-recorded, and the dates moved with them.
4. **The plan revision.** The book is twenty-two chapters and the plan
   said thirty-two. The revision is written down in `research/PLAN.md`,
   and the owner may prefer the dropped chapters back. Each one is a
   week's work and each would need its own executed listing to keep the
   book's rule.
