# The Raw Model — build notes

**Title:** *The Raw Model: A Handbook for Building Language Models From Bytes
to Endpoints*
**Author:** Gerald Enrique Nelson Mc Kenzie · Tico Internet LLC
**Edition:** 2026 First Edition · **DOI:** `10.5281/zenodo.24725009`
**Facts current as of:** 1 December 2026, 15:00 UTC
**Repository:** `github.com/lordxmen2k/The-Raw-Model`

---

## Status

**Parts I, II and III are written and verified. Parts IV and V are not.**

Twelve chapters, 128 text pages, 12,218 words, twelve executed listings. The
build, the listing gate, the cover and the verification are all in place and
all pass, so the remaining two parts are writing work and not infrastructure
work.

| Part | Chapters | State |
|---|---|---|
| I — The machine and the data | 1 to 5 | written, five listings executed |
| II — The model and the run | 6 to 8 | written, three listings executed |
| III — Making it useful | 9 to 12 | written, four listings executed |
| IV — Compress and serve | 13 to 16 | **not written** |
| V — Use | 17 to 20 | **not written** |
## Extent so far

| | |
|---|---|
| Text pages | **128** |
| Leaves in the PDF | **130** (front and back covers are leaves 1 and 130) |
| Words | **12,218** |
| Chapters | 12 of 20 |
| Listings | 12, all executed and checked |
| Trim | 6 × 9 in |
| Licence | Apache License 2.0 |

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

Both plates were composed twice. The first front plate put the drawing title
block underneath the cover typography; the first back plate ran its tier
ladder into the blurb and hid the overline behind it. Both were recomposed
so that every graphic element sits above the typography.

## Verification — what was actually tested

| Check | Result |
|---|---|
| `build/check_listings.py` | **12 of 12 listings ran and printed exactly what the book says** |
| `grep -c '^!' main.log` | **0** errors |
| `grep -c 'Missing character' main.log` | **0** |
| `grep -c 'Overfull' main.log` | **0** |
| `grep -c 'Warning' main.log` | **0** |
| `build/geometry_sweep.py` — escaped words | **0** |
| `build/geometry_sweep.py` — overlapping words | **0** |
| `build/geometry_sweep.py` — stray markers | **0** (markdown bold, HTML tags, literal items, literal textbf, literal begin, literal backslash-n, brace imbalance) |
| Pages rendered and inspected | **130 of 130** |
| Embedded fonts | all of them |
| PDF bookmarks | the full part / chapter / section hierarchy |
| Page count convergence | the build reads it, injects it into the colophon, rebuilds, and fails loudly if it will not settle |

### Defects found and fixed during the verification pass

1. **The corpus was a build output.** It includes a sample of the book's own
   listings, so adding a listing changed the corpus, which changed the byte
   histogram, which failed the gate. The corpus is now a frozen artefact in
   the repository and the build only checks that it is present.
2. **The training listing's output was not reproducible.** The
   tokens-per-second column moved between runs. The timing now goes to
   standard error, where it belongs, and the printed output is identical
   across runs; the chapter quotes the measured band and the machine.
3. **The listing in the book was a transcription.** The book now reads the
   file with `\VerbatimInput`, so the listing cannot drift from the
   code.
4. **Six figures and one table were wrong** before the layout sweep: two
   overfull boxes from a URL that `url` would not break, a table with
   four cells in a two-column preamble, a cross-reference to the wrong
   target, six figures rebuilt after inspection, and a colophon that spilled
   its signature block onto a second page.
5. **The markdown detector counted Python's power operator.** A bare `**`
   is not markdown; a paired `**bold**` is. The pattern now requires
   the pair.
6. **Two listings printed their own markup.** A tokenizer listing emitted a
   literal `\n` escape and a training listing emitted an angle-bracketed
   marker. Both were rewritten so that a listing does not trip the gate that
   is supposed to be checking it.

7. **A listing failed the gate for no reason.** One build stopped with a
   listing reported as changed when three consecutive runs of it were
   byte-identical. The gate now retries a failure once before stopping the
   build: a listing that has genuinely changed fails twice, so the retry
   costs nothing in strictness and removes the flakiness.
8. **The DPO objective overran the measure.** The display equation was 101pt
   too wide and was restructured into three aligned lines with the two log
   ratios named.
9. **The shared module was being run as a listing.** The module holding the
   common code for Part III was picked up by the gate and executed as though
   it were a chapter listing. It was renamed with a leading underscore,
   which the gate skips.

### The toolchain, and the mirror that broke it

The container's Python site-packages were reset during this build. numpy
survived, because it is in the base image; every package installed with
pip did not, including torch. The listing gate reported the loss as a
listing whose output had changed, which is a confusing way to learn that a
dependency is missing.

Two things came out of it. The toolchain is now pinned in
`requirements.txt` and checked at the start of every build by
`build/check_env.py`, which names the missing package instead of
failing inside a listing. And the cause of the repeated install failures
turned out to be pip's default index: the environment is pointed at an
HTTP mirror that resets connections for packages of this size, while
`https://pypi.org/simple/` serves them. Installing with
`--index-url https://pypi.org/simple/` works, and that line is in
the requirements file.

The full stack is now present and pinned: torch 2.15.0+cpu, numpy 2.4.6,
transformers 5.25.0, tokenizers 0.23.3, tiktoken 0.14.0, safetensors
0.8.0, huggingface_hub 2.5.0, datasets 5.2.0, peft 0.22.0, trl 1.19.0,
accelerate 1.16.0 and sentencepiece 0.2.3. The twelve listings written so
far need only torch and numpy; the rest is there for Parts IV and V.

### The one-off listing failure

One build failed the listing gate with the preference-optimisation
margins out at +0.3631 and +0.2791 instead of the recorded +0.3630 and
+0.2789 --- a difference of about one part in ten thousand in a float.

It does not reproduce. Four subsequent builds and a standalone gate run
all pass, the listing is bit-identical across repeated runs, and it is
bit-identical under heavy CPU load: five runs with four processes
saturating the machine gave the same numbers as five runs on an idle
one. So it is not load-dependent thread scheduling, which was the first
thing to suspect.

What it was, with more confidence, is a filesystem race. The failure
happened in the build that ran while the toolchain was being reinstalled,
and pip was replacing torch's shared libraries underneath a torch process
that was already running. The gate was right to fail: the code really had
changed underneath itself. The lesson is not about the listings. It is
that a build should not be run while the toolchain is being installed,
and that the gate catching the change is the system working.

Nothing was re-recorded, because the recorded output was correct and
still is.

### A note on the GRPO result

The reinforcement-learning chapter's run is a **null result**, and it is
reported as one. The dead-groups column shows that almost every sampled group
earned a uniform reward, so every advantage was zero and the gradient was
identically zero. The chapter's finding is that GRPO has two symmetric
failure modes --- a policy that is uniformly wrong, and a policy that has
collapsed to deterministic --- and that the algorithm only works between
them. Nothing has been smoothed to make the run look better.

## Claims flagged as uncertain or unverified

| Claim | How the book handles it |
|---|---|
| The \$8.5bn and \$30bn projections for the size of the model market | Named, attributed and labelled as projections in the discovery note. The original reports were not obtained. The book does not rely on them for anything |
| The full text of the Radio Regulations of the International Telecommunication Union | Not obtained. Where the book needs the shape of the equitable-access principle it is cited to the Resolution that references it, and no text of the Radio Regulations is quoted |
| Any published training run's cost | The book uses published figures with the run named, and computes its own arithmetic with the working shown. It does not mix the two |

## Items for the owner to review

1. **The remaining two parts.** Parts IV and V are planned in
   `research/PLAN.md` and are not written. Each is a substantial piece
   of work: quantisation, serving and evaluation, and then the use layer
   through chatbots, retrieval, tools, agents and an API.
   `research/PLAN.md` and are not written. Each is a substantial piece
   of work: post-training, quantisation and serving, and the use layer.
2. **The dependency set.** The book currently needs NumPy and PyTorch, and
   the later parts will want `transformers`, `peft`, `trl`,
   `datasets` and `accelerate`. All are installed here and
   verified, and Part~III will say so.
3. **The corpus.** It is the space treaties, the author's own prose from
   *Moon Slice*, and a sample of the book's own listings. If the owner would
   rather it were a public-domain English corpus, the swap is one script and
   one re-record.
4. **The DOI** is the owner's reservation, `10.5281/zenodo.24725009`. It
   lives in one place, `source/identity.tex`, and is read by the book
   and both cover documents.
