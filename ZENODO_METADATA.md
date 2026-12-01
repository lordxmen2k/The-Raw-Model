# Zenodo deposit metadata — The Raw Model

## Title

The Raw Model: A Handbook for Building Language Models From Bytes to Endpoints

## Description

**One model, built in public, from a raw corpus to a served endpoint --- and
every listing in the book was executed before it was printed.**

This is a handbook for building advanced AI models from nothing: a corpus you
did not download, a tokenizer you trained, a gradient you computed by hand, an
attention layer you checked against PyTorch's own implementation, a training
loop that produces a falling loss and a measurable tokens-per-second figure,
and a set of post-training methods that are implemented rather than described.
Three tracks on one spine --- a laptop, a workstation, a cluster --- and
every chapter labelled with what it costs in hardware, wall-clock time and
money.

**The rule the book is built on: every listing printed in it is a file in the
repository, and the file is the file that was executed.** There is no
transcription step, so there is nothing that can drift. On every build a gate
re-runs all twelve listings and fails the build if any of them prints
something other than what the book says it prints. A separate gate compares
the cover plates with the cover typography, because the layout sweep cannot
see a rasterised background.

**Three of the results are null, and the book reports them as null.** The
supervised fine-tuning chapter shows a loss falling from 5.5845 to 1.2928
with the model getting none of the eight arithmetic questions right, because
the defective loss normalisation divides by the sequence length instead of
the response length and so trains at an effective learning rate seven and a
half times too small. The preference-optimisation chapter shows the margin
going from zero to +0.2789 and the chosen-wins rate from 0 to 75 per cent,
with the model still unable to compute anything: a preference is not a
capability. The reinforcement-learning chapter is a null result and says so
--- almost every sampled group earned a uniform reward, so every advantage
was zero and the gradient was identically zero --- and the finding is that
GRPO has two symmetric failure modes, a policy that is uniformly wrong and a
policy that has collapsed to deterministic, and it only works between them.
Nothing has been smoothed to make a run look better.

**Part I --- the machine and the data.** What a corpus is before it is a
corpus, and the four decisions that make it one. Tensors, shapes, and the
three operations a transformer is made of. An automatic differentiation
engine written by hand in about a hundred lines, with the finite-difference
gradient check that tells you the engine is right --- and with the three
bugs its first run found, because the listing is the file that ran. A
byte-pair encoder built from first principles, with the measurement that
matters: one vocabulary, three documents, and a quarter more tokens for the
same bytes on the document it was not trained on. The loss, the perplexity,
and what a model is actually claiming.

**Part II --- the model and the run.** Attention from scratch, checked
against the framework's, with the four ways to get it subtly wrong and the
detail that cost the author an hour: the scale depends on the head
dimension, not the model width. The block, and the model made of blocks,
with its parameter budget and the first loss as a diagnostic --- a correctly
initialised model starts at exactly log(V). Then the training loop:
contiguous blocks rather than shuffled windows, warm-up then cosine decay,
gradient clipping, an evaluation loss as well as a training loss, and a
measured 14,000 tokens per second on two CPU cores. And the decoder, which
collapses to an unbroken run of spaces under greedy decoding, because the
most likely byte in English prose is a space.

**Part III --- making it useful.** Mid-training with an anneal, and a
forgetting measurement that turns out to be unavailable at this scale
because the base model had not converged. Supervised fine-tuning and the
defect that affected most trainers. Direct preference optimisation without a
reward model, where the frozen reference is the whole stability argument
and the margin is the quantity to watch. And reinforcement learning with a
verifiable reward, where the dead-groups column is more informative than the
loss.

**The hardware ladder is the book's central device.** Tier 0 is a laptop CPU
and takes minutes. Tier 1 is one GPU and takes hours. Tier 2 is a node and
takes days. Tier 3 is a cluster and takes weeks. Every chapter says which
tier it is on, what it costs, and what the reader has at the end, so that the
distance between the laptop and the frontier is arithmetic rather than
mystery.

Parts IV and V --- quantisation, llama.cpp, serving, evaluation, and then the
use layer through chatbots, retrieval, tools, agents and an API --- are
written next, on the same spine, with the toolchain already pinned.

12 chapters so far · 128 pages · 12 executed listings, each with its
verified output · Apache
License 2.0.

## Creators

- **Name:** Nelson Mc Kenzie, Gerald Enrique
- **Affiliation:** Tico Internet LLC

## Fields

| Field | Value |
|---|---|
| Upload type | Publication → Book |
| Publication date | 2026-12-01 |
| Publisher | Tico Internet LLC |
| Language | English |
| Version | v1 |
| Rights | Open access |
| Licence | Apache License 2.0 |
| Related identifiers | DOI 10.5281/zenodo.24725009 |

## Keywords

### Ten generic search terms

1. large language models
2. machine learning
3. deep learning
4. neural networks
5. AI engineering
6. generative AI
7. model training
8. fine-tuning
9. PyTorch
10. artificial intelligence

### Ten specific to this book

1. llama.cpp
2. GGUF quantisation
3. GRPO
4. RLVR
5. DPO
6. Muon optimiser
7. nanoGPT
8. KV cache
9. speculative decoding
10. byte-pair encoding

## Notes for the depositor

- The **generic list** is the vocabulary a reader reaches for without knowing
  the field's jargon.
- The **specific list** is made of instruments and techniques that each
  appear in the book by name, so a search on any one of them lands on a
  chapter that uses it.
- The Zenodo record for this DOI is **reserved and not yet published**. The
  owner releases books at their own pace.
- The repository linked from the book's copyright page holds every listing,
  the research ledger and the build scripts, so the book can be re-verified
  from scratch.
