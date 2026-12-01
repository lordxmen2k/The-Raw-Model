# Book 8 — discovery: an AI handbook from raw bytes to a served endpoint

**Status:** Phase 1 (discovery). Not yet approved, not yet written.
**Prepared:** 1 December 2026.
**Request:** a handbook on advanced AI model creation, from nothing (data, no
pretrained weights) through pretraining, fine-tuning and frontier-lab
techniques, in Python, combining beginner, intermediate and advanced tracks,
including llama.cpp and other tools, and covering use of the finished model
through chatbots, agentic workflows, APIs and applications. **No page limit.**

---

## 1. Demand: 8/10

Demand is not in doubt and the evidence is unusually direct.

**The primary artefacts people learn from are free, and they are enormous.**

| Repository | Stars, 1 Dec 2026 |
|---|---:|
| huggingface/transformers | 169,479 |
| ggml-org/llama.cpp | 136,905 |
| vllm-project/vllm | 97,966 |
| mlabonne/llm-course | 85,383 |
| karpathy/nanoGPT | 65,252 |
| karpathy/llm.c | 31,596 |
| karpathy/nn-zero-to-hero | 26,122 |
| karpathy/llama2.c | 20,490 |
| huggingface/trl | 19,882 |
| karpathy/micrograd | 19,203 |

(Counts taken live from the GitHub API on 1 December 2026.)

Karpathy's *Let's build GPT: from scratch, in code, spelled out* has 8.18
million views. His nano repositories together crossed 120,000 stars by
July 2026. The demand is for **code you can read and run**, and it is
enormous.

**The paid books are selling.** Raschka's *Build a Large Language Model (From
Scratch)* (Manning, 2024) carries an Amazon **Best Books of 2026 So Far**
badge and a **287,652** "previous year in print" figure.

**The supply of new titles accelerated through 2026**, which is itself a demand
signal:

- Lambert, *Reinforcement Learning from Human Feedback and LLM
  Post-Training* (Manning, July 2026), with a free online book and a course
- Raschka, *Build a Reasoning Model (From Scratch)* (Manning, 2026)
- Wengrow, *A Common-Sense Guide to AI Engineering* (PragProg, May 2026)
- *The AI Engineering Bootcamp: Build, Ship, Share* (Wiley, 21 Dec 2026)
- Rellor, *llama.cpp Projects Handbook*

**There is a specific, underserved cohort.** The owner is writing for people
who have just left an AI model company and for programmers with no AI
exposure. Both need the whole line, and neither is served by a book that
starts with a base model or an API key.

## 2. Gap: 7/10 — lower than the Moon's, because this field is crowded and
the incumbents are good

This is the honest finding and it should be stated before the good news.
The space is **not** empty.

### What is occupied

| Segment | Occupant | Note |
|---|---|---|
| From-scratch pretraining | Raschka, *Build a Large Language Model (From Scratch)* (Manning, 2024) | The incumbent. Amazon Best Books of 2026. Covers architecture and pretraining from the ground up, then fine-tuning a small model |
| From-scratch reasoning | Raschka, *Build a Reasoning Model (From Scratch)* (Manning, 2026) | **Explicitly starts from a pre-trained LLM** and refers the reader back to the first book |
| Post-training, frontier methods | Lambert, *RLHF and LLM Post-Training* (Manning, July 2026) | Free online version plus a course |
| Training runs as reference | `h9-tec/LLM-Training-Handbook`, free on GitHub | 23 chapters, five parts, anchored in OPT-175B, Llama 3.1 405B, DeepSeek-V3, BLOOM and SmolLM3 |
| Local inference, llama.cpp | Rellor, *llama.cpp Projects Handbook* | Run, quantize, optimize, deploy, GGUF, RAG, agents |
| Applications and agents | Huyen (*AI Engineering*, O'Reilly 2025); Wengrow (PragProg 2026); the Wiley bootcamp (Dec 2026); Iusztin & Labonne (*LLM Engineer's Handbook*, Packt, 523 pp) | Deep and well-served |
| "AI Bible" positioning | A shelf of thin self-published titles: *The AI Engineering Bible* and *The LLM Bible* (Caldwell), *The Agentic AI Bible* (Reid), *The AI Engineering Bible: Communication & Creative Prompts* (Scancella, 708 pp), *The Claude AI Bible* | No technical depth; see the warning in section 5 |

### What is actually open

**Gap 1 — The arc.** Every incumbent owns one segment of the line. Raschka's
from-scratch book stops at a fine-tuned small model. Lambert assumes a base
model and a cluster. Rellor assumes you already have a GGUF. Huyen and
Wengrow assume an API key. The `h9-tec` handbook is the most complete
training reference in existence and **has no deployment end at all** — it stops
at evaluation and checklists.

Nobody holds **raw bytes → curation → tokenizer → architecture → optimizer →
the training run → scaling decisions → mid-training → post-training →
quantisation → serving → your own chatbot → your own agent → your own API**
in one continuous path, with code.

**Gap 2 — The hardware ladder.** This is the sharpest opening and it is the
owner's own instinct. `h9-tec` is excellent on the economics — its cost
arithmetic and MFU tables are better than anything in print — but it is
reference prose. You cannot run a chapter of it. Meanwhile every from-scratch
book assumes a GPU the reader may not have.

A book in which **every chapter declares a hardware tier, and the code has a
single switch**, is not owned by anyone:

- **Tier 0** — laptop CPU, minutes. NumPy forward and backward pass, a
  character-level tokenizer, a few million parameters, quantisation to GGUF,
  llama.cpp serving.
- **Tier 1** — one consumer GPU, hours. PyTorch, a small transformer on real
  text, LoRA and full fine-tuning, DPO, evaluation harnesses.
- **Tier 2** — an 8-GPU node, days. Mid-training, GRPO/RLVR, distillation,
  vLLM serving, throughput work.
- **Tier 3** — a cluster, weeks. Parallelism strategy, FP8 and mixed
  precision, scaling-law ablations, the frontier-technique deltas.

**Gap 3 — Reproducible failure.** The `h9-tec` handbook has the best incident
material in existence — loss-spike mechanisms, the SFT loss-normalisation
defect that affected most trainers, the GPT-4o sycophancy rollback of April
2025, R1 failure modes, reward hacking, benchmark leakage — and it is
prose. A book can **inject each failure into a runnable notebook**: watch the
loss spike, catch it, fix it. That converts a reference into a teacher, and
it is the thing a reader who has just left a model company most needs.

**Gap 4 — Your own model, end to end.** Train it, then quantise **your**
checkpoint to GGUF, serve **it** in llama.cpp, put **it** behind a chat UI,
give **it** tools as an agent, expose **it** as an API, evaluate the product.
The llama.cpp book starts from a downloaded GGUF; the training books stop at
a checkpoint. The hand-off from your checkpoint to your endpoint is
unoccupied.

**Gap 5 — Discovery of the good free thing.** `h9-tec/LLM-Training-Handbook`
has **46 stars**. It is the best-documented competitor and almost nobody has
found it. That tells us the bottleneck in this field is not discoverability
and not competition. It is that **there is no book-shaped artefact that
combines depth with runnable code**. That is the opening.

## 3. The structural recommendation: one spine, three tiers

The owner's request — "combine beginner, intermediate and advanced tracks" —
is right, but the standard way of doing it fails: parallel tracks produce a
toy beginner part, a disconnected advanced part, and a reader who cannot tell
which parts are load-bearing.

**Recommended: one continuous spine with a hardware ladder.**

Build **one model, in public, from raw text to a served endpoint.** Every
track touches that same model. Track A is the laptop version of it, Track B
is the rented-GPU version, Track C is the cluster version and the
frontier-technique deltas. The reader's code stays **one codebase they grow**,
not three books in a trenchcoat, and every chapter can be labelled with what
it costs to run.

### Proposed parts

| Part | Content | Tiers |
|---|---|---|
| **0. The machine and the data** | Bytes to corpus; tokenizer from first principles and fertility; tensors; forward and backward pass written in NumPy before PyTorch; a micrograd-style autodiff built by hand | 0 |
| **I. The model and the run** | Transformer architecture and attention; optimizers including Muon and MuonClip; schedules including WSD; the training loop; stability and loss spikes; precision (FP16, BF16, FP8, MXFP8, NVFP4); parallelism (data, tensor, pipeline, FSDP) and measured MFU; the cost arithmetic; scaling decisions and how ablations are actually run | 0 → 3 |
| **II. Making it useful** | Mid-training, annealing and long-context extension; SFT including response-only masking and the loss-normalisation defect; DPO and RLHF; GRPO and RLVR; distillation; agentic post-training with environments and verifiable rewards | 1 → 3 |
| **III. Compress and serve** | Quantisation to GGUF; llama.cpp; vLLM and TGI; KV cache, batching, speculative decoding; throughput and cost per token; evaluation harnesses | 0 → 2 |
| **IV. Use** | Your model behind a chat UI; RAG; tool use and the agent loop; exposing it as an API; product evaluation; the safety and cost questions a deployed model raises | 0 → 2 |
| **Appendices** | Hardware and cost tables by tier; the incident index; pre-flight checklists; a reading list keyed to Lambert, `h9-tec` and the primary papers | — |

**The editorial device that makes it work: every chapter opens with a "What
this costs" box** — tier, wall-clock, dollars, and what the reader will have
at the end. That is the book, and no competitor has it.

## 4. Scope risk, stated plainly

"Frontier lab techniques" + "from zero" + "deployment" + "three tracks" is
**900–1,400 pages**. The owner has set no page limit, so that is acceptable
— but the risk is thinness, not length. Mitigation: **depth where the reader
will actually run the code** (the training core and the deployment end),
breadth elsewhere **acknowledged with citations** to Lambert and `h9-tec`
rather than re-derived.

## 5. One warning about the positioning

**Do not position the book as an "AI Bible."** That shelf is already owned by
a cluster of thin, self-published titles with no technical substance — *The
AI Engineering Bible* and *The LLM Bible* (Caldwell), *The Agentic AI Bible*
(Reid), *The AI Engineering Bible: Communication & Creative Prompts*
(Scancella), *The Claude AI Bible*. Competing there is competing on the
"comprehensive" promise, which is the one promise a reader cannot verify from
a product page.

The house's other books position on a **specific, checkable question**:
*Nobody Has Checked*, *The Denominator*, *The RootSmith Handbook*, *Keeping
It Safe in the Age of AI*, *Moon Slice*. The equivalent here is not "the
complete guide". It is **the arc, and the hardware ladder** — the only book
where you can follow one model from raw bytes to a live endpoint, and know
what every step cost.

Deliver the "bible" **structurally** — completeness, a working index, a
reference appendix, a reading list — rather than in the title.

## 6. Title candidates

1. **The Raw Model** — *A Handbook for Building Language Models From Bytes to
   Endpoints*  **(recommended)**
2. **Bytes to Endpoints** — *The Complete Handbook for Training and Shipping
   Your Own Language Model*
3. **No Pretrained Weights** — *Building a Language Model From Raw Data, and
   Everything After It*
4. **The Build Book** — *A Handbook From Raw Bytes to a Running Model*
5. **One Model, Three Tiers** — *The Handbook for Building and Shipping
   Language Models on Any Hardware*

## 7. Sources

All figures live. Repository counts from the GitHub API on 1 December 2026.
Book metadata from the publishers' own pages and the Manning livebook
catalogue. The `h9-tec` chapter structure was read from the repository's own
README at
`https://raw.githubusercontent.com/h9-tec/LLM-Training-Handbook/main/README.md`.
