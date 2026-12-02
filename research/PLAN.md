# The Raw Model — research plan

**Working title:** *The Raw Model: A Handbook for Building Language Models From
Bytes to Endpoints*
**Author:** Gerald Enrique Nelson Mc Kenzie · Tico Internet LLC
**Edition:** 2026 First Edition · Apache License 2.0
**DOI:** `10.5281/zenodo.24725009`
**Repository:** `github.com/lordxmen2k/The-Raw-Model`
**Facts current as of:** 1 December 2026, 15:00 UTC

---

## 1. The claim discipline

Every number in this book is one of five things, and the book says which.

1. **A measurement.** A quantity the book's own code computed. The listing
   and its output are in the book, and the harness in `build/check_listings.py`
   re-runs it.
2. **A published figure.** A number from a paper, a repository, a benchmark
   leaderboard or an official specification, cited to the source.
3. **A cost.** A price or a wall-clock time for running something, either
   measured on the reference machine or quoted from a provider. The book
   names the machine.
4. **A forecast.** Never used as evidence. Named only where the forecast
   itself is the subject.
5. **An estimate.** The author's own, with the working shown.

**The code rule.** Every listing printed in the book is a file in the
repository, and the file in the book is the file that was executed. The
book does not contain a listing that does not run, and a listing whose
output has changed is a build failure, not a sentence to be reworded.

## 2. The architecture — one spine, three tiers

The reader builds **one model**, in public, from raw bytes to a served
endpoint. Every track touches that same model. The reader's code stays one
codebase that grows.

- **Track A — the laptop.** Tier 0. NumPy before PyTorch, a character-level
  tokenizer, a few million parameters, a training loop on CPU, quantisation
  to GGUF, and llama.cpp serving it.
- **Track B — the workstation.** Tier 1. PyTorch, a small transformer on real
  text, mid-training, SFT, DPO, evaluation harnesses, an API.
- **Track C — the cluster.** Tier 2 and Tier 3. Parallelism strategy,
  precision, Muon and MuonClip, GRPO and RLVR, distillation, vLLM, the
  frontier-technique deltas.

**Every chapter opens with a "What this costs" box**: tier, wall-clock,
dollars, and what the reader has at the end.

## 3. Parts and chapters

### Part I — The machine and the data (Tier 0)
1. Bytes to corpus: what a text file actually is, and what a training corpus
   has to be before it is a corpus.
2. Tensors, shapes and the three operations a transformer is made of.
3. The forward pass, written in NumPy, and the backward pass written by
   hand: a micrograd-style autodiff engine built from scratch.
4. Tokens: byte pairs from first principles, fertility, and what it costs
   when your corpus is not English.
5. The loss, the perplexity, and what a language model is actually claiming.

### Part II — The model and the run (Tier 0 → 3)
6. Attention, heads, masks and the shape of everything.
7. The block: MLP, residual stream, normalisation, and why the order matters.
8. The training loop: batching, the optimiser step, mixed precision, the
   first loss curve.
9. Stability: loss spikes, their mechanisms, and how to catch one.
10. Optimisers: SGD to AdamW to Muon and MuonClip, and what each is for.
11. Schedules and hyperparameters: cosine, WSD, and which knobs actually
    warrant tuning.
12. Precision: FP16, BF16, FP8, MXFP8 and NVFP4, and their failure classes.
13. Parallelism: data, tensor, pipeline, FSDP; the MFU arithmetic; and what
    a single node cannot do.
14. The economics: the cost of a training run, computed, and what the
    published runs cost.
15. Scaling decisions: scaling laws, ablations, and how a lab actually
    chooses.
16. Data at scale: deduplication, mixture design, synthetic data, and the
    calendar time nobody budgets for.

### Part III — Making it useful (Tier 1 → 3)
17. Mid-training: annealing, curricula, checkpoint averaging, long context.
18. Supervised fine-tuning: the recipe, the masking, and the loss
    normalisation defect that affected most trainers.
19. Preference optimisation: reward models, DPO, and the GPT-4o sycophancy
    rollback.
20. RL for reasoning: GRPO, RLVR, the R1 pipeline, and its failure modes.
21. Distillation: three forms, when it works, and when it does not.
22. Agentic post-training: environments, tool-use data, verifiable rewards.

### Part IV — Compress and serve (Tier 0 → 2)
23. Quantisation: from FP32 to GGUF, and what each step costs.
24. llama.cpp: serving your own checkpoint on a laptop, and what the flags
    do.
25. Serving at scale: vLLM and TGI, batching, the KV cache, and cost per
    token.
26. Speculative decoding and the other ways to make tokens cheaper.
27. Evaluation: the harnesses, the benchmarks that carry signal, and the
    ones that do not.

### Part V — Use (Tier 0 → 2)
28. Your model behind a chat interface.
29. Retrieval-augmented generation: when it helps, and when it is a
    liability.
30. Tools and the agent loop: from a function call to a system that
    finishes a task.
31. An API: exposing your model, and the operational questions that follow.
32. What it costs to run, what it costs to get wrong, and what to log.

### Appendices
A. Hardware and cost tables by tier.
B. The incident index: the failures, their signatures and their fixes.
C. Pre-flight checklists for each stage.
D. Reading list: the papers, the repositories and the books, keyed to
   chapters.
E. The full listing index, with the file path and the verified output for
   every listing in the book.

## 4. The code repository

`code/` holds every listing in the book, one file per listing, numbered by
part and chapter. Each file:

- runs standalone on the reference machine;
- prints the output the book reproduces;
- carries its expected output alongside it in `<name>.expected.txt`.

`build/check_listings.py` runs every file, compares stdout with the
expected output, and fails the build on a mismatch. The book's own
`build.sh` calls it. A listing that drifts is a broken build.

## 5. Decision log

- **D1 — One spine, not three tracks.** The owner's request for three tracks
  is delivered as three hardware tiers on one codebase, not as three
  parallel books. A parallel-track book gives the beginner a toy and the
  expert a disconnected appendix.
- **D2 — The listing in the book is the file that ran.** No listing is
  transcribed by hand; the book includes the file.
- **D3 — The "What this costs" box opens every chapter.** It is the
  differentiating device and the one thing no competitor has.
- **D4 — The build is the test.** `build/check_listings.py` is run by
  `build.sh`, so a stale output fails the build.
- **D5 — Frontier techniques are cited, not re-derived.** Where Lambert or the
  `h9-tec` handbook is the authority, the book says so and points at it.
  Re-deriving a frontier method in a Tier-0 book would be theatre.
- **D6 — The listing gate is a build gate, not a report.** Every listing is
  re-executed on every build and the build fails if the output has moved.
  The listing in the book is the file that ran.
- **D7 — The corpus is a frozen artefact, not a build output.** It includes
  a sample of the book's own listings, so regenerating it on every build
  would move the corpus listing's own numbers and fail the gate. The corpus
  is rebuilt deliberately, by hand, and the expected outputs are re-recorded
  with it.
- **D8 — The timing goes to standard error.** Wall-clock time is the one
  quantity in a training listing that is not reproducible. A listing whose
  printed output changes from run to run cannot be compared against a
  recorded expectation, so the timing is printed to standard error and the
  chapter quotes the measured band and the machine.


---

## 6. Plan revision, 1 December 2026

The plan above was written before the research was done, and it listed
thirty-two chapters. It was too many. The research plan also says that
the research must fit the structure and not the other way round, and
when the chapters of Parts I to III were written it became clear that a
number of the planned chapters were not chapters at all but sections:
the material on precision, on parallelism, on the economics of a
training run and on scaling decisions was either already covered in
the chapters that were written, or was better cited than re-derived
at this size.

The book is twenty-two chapters, and the revision is recorded here so
that the difference between the plan and the book is visible rather
than hidden.

### What the plan had, and where it went

- Parts I and II (chapters 1 to 8) are as planned: the corpus, the
  tensors, the autodiff engine, the byte-pair encoder, the loss, the
  attention, the block, the training loop.
- The plan's chapters 9 to 16 on stability, optimisers, schedules,
  precision, parallelism, the economics of a run, scaling decisions
  and data at scale were not written as separate chapters. Their
  material is cited rather than re-derived: the precision material
  appears where it is needed, in the quantisation chapter (13) and
  the serving chapter (15); the parallelism and economics material
  appears in the operating-cost chapter (22); the data material is in
  the corpus chapter (1). Decision D5 in the plan already said that
  frontier techniques are cited, not re-derived, and the trim follows
  that decision rather than contradicting it.
- The plan's distillation and agentic post-training chapters (21 and
  22) were folded into the chapters that measure them: distillation
  into chapter 16, where a teacher and two students are trained and
  compared, and agentic post-training into chapter 20, where the tool
  policy is trained on tool-use data and measured against a control.
- Part IV (chapters 13 to 17) is quantisation, GGUF, serving, making a
  token cheaper, and evaluation.
- Part V (chapters 18 to 22) is the chat interface, retrieval, the
  agent loop, the API, and the operating cost and the log.

### What the revision does not change

The claim discipline is unchanged: every number in the book is a
measurement, a published figure, a cost, a forecast or an estimate, and
the book says which. The listing gate is unchanged and is still a build
gate. The corpus is still a frozen artefact. The three null results
found in the research (the fine-tuning defect's effect on capability,
the GRPO dead groups, and the speculative decoding speed-up of 0.30x)
are reported as null results.
