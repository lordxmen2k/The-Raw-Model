# The AI book market, measured — 1 December 2026

A demand-and-gap survey of the AI book field, to decide where a book with
high demand and a real gap could go. Demand is measured by the popularity
of the tooling in each area, read live from the GitHub API on 1 December
2026. The gap is measured by what is actually published.

This is the discovery record for the book after *The Raw Model*.

---

## 1. The finding that changes the strategy

**The AI book market has a supply problem, not a demand problem.**

The demand is enormous and verifiable: `claude-code` 157,803 stars,
`llama.cpp` 136,954, `openai/whisper` 113,941, `vLLM` 97,988,
`OpenHands` 94,705, `langchain` 150,260, `cline` 72,030.

The supply is of two kinds, and neither is what a careful book looks like.

**Kind one — the content farm.** One Amazon author page, *Team Chatvariety*,
lists **152 books**. The catalogue runs from *LLM Inference Engineering* and
*GPU Kernel Engineering for LLM Inference* through *MCP Engineering* and
*The Agentic Coding Playbook* to *EV Traction Motor Control Engineering*,
*Battery Energy Storage System Engineering* and *Off-Road Driving Skills*.
A second team, *ChatStick*, publishes the same material under overlapping
titles — *Inference at Full Throttle* and *AI Inference Optimization
Engineering* are the same book with the same subtitle — and sells it as a
six-book set. These are not authors. They are operations.

**Kind two — the single good book per area.** Every hot subfield has exactly
one title from the team that built the tool: *Hands-On LLM Serving and
Optimization* (O'Reilly, Chi Wang and Peiheng Hu, the vLLM authors, April
2026, 374 pp); *AI Agents in Action*, 2nd ed. (Manning, June 2026);
*Building Live Voice Agents* (O'Reilly, November 2026, 564 pp, an Amazon
**Best Books of 2026**); *AI Evals in Practice* (O'Reilly, September 2026).
These are good books. There is one per area, and then a flood.

**The commercial caveat, stated plainly.** Amazon's **#1 best-selling
Generative AI book** in 2026 is *Co-Existence: The Next Phase of AI* by Ethan
Mollick and Pengui — a book about AI's social phase, not a technical one.
The #1 in AI and Machine Learning is *The AGI Chronicles*. The technical
shelf, where this house works, is not where the volume is. That is a real
constraint on expectations and it argues for depth over breadth and a narrow,
checkable question over a wide survey.

## 2. Area by area

| Area | Demand (tooling stars, 1 Dec 2026) | Credible titles published | Gap |
|---|---|---|---|
| **Agents** | claude-code 157,803; langchain 150,260; OpenHands 94,705; cline 72,030; autogen 61,965; crewAI 61,418; aider 50,339; openai-agents 30,976; SWE-agent 20,904 | *AI Agents in Action* 2e (Manning, Jun 2026); *Agentic AI Engineering*; *Building Applications with AI Agents*; *Building Agentic AI Systems*; *Agentic Design Patterns* | **3/10** — at least six different "top 15 agentic AI books" listicles exist, which is itself the evidence that the area is oversupplied |
| **Inference / serving** | llama.cpp 136,954; vLLM 97,988; ray 44,429; sglang 39,274; TGI 10,876; triton 11,176 | *Hands-On LLM Serving and Optimization* (O'Reilly, Apr 2026, 374 pp); *AI Inference at Scale* (O'Reilly, Oct 2026, 80 pp); plus a cluster of near-duplicate thin titles from two pseudo-publishers | **5/10** |
| **Speech / voice** | whisper 113,941; whisper.cpp 55,759; coqui TTS 46,292; faster-whisper 27,164 | *Building Live Voice Agents* (O'Reilly, Nov 2026, 564 pp); *Building Speech AI* (Apress, free online); *Speech Language Models* (O'Reilly **video** only); Jurafsky and Martin SLP3 (free) | **6/10** |
| **Evaluation** | promptfoo 27,906; deepeval 19,822; openai/evals 19,826; ragas 16,494; lm-eval-harness 14,569 | *AI Evals in Practice* (O'Reilly, Sep 2026); *Practical LLM Evaluation for Production Systems* (O'Reilly, Jun 2026); *Reliable Evaluations for LLMs and AI Agents* (Springer); one KDP | **5/10** |
| **Security** | garak 10,275; llm-guard 3,225; modelscan 803 | *Jailbreaking LLMs* (O'Reilly, Aug 2026); five thin self-published titles | **5/10** |
| **Multimodal** | SAM 55,208; diffusers 34,994; CLIP 34,688 | *Large Vision-Language Models* (Springer, by the original authors); *Vision Language Models* (O'Reilly, Jun 2026, 408 pp); two KDP | **5/10** |
| **RAG / context** | llama_index 53,098; faiss 42,000; qdrant 35,843; chroma 29,814; semantic-kernel 28,821 | many, mostly 2023-24 and visibly stale against the 2026 tooling | **3/10** |
| **Interpretability** | TransformerLens 4,121; captum 5,727 | almost entirely free Anthropic material and surveys | demand too low to carry a book |
| **Edge / on-device** | llama.cpp 136,954 (shared with inference) | a KDP cluster and one O'Reilly chapter | **6/10**, demand proxy is weak |

## 3. The gap, stated correctly

**No AI subfield has a hole the size of the Moon's.** Every hot area now has
at least one credible title from the team that built the tool. Any plan that
says "nobody has written about X" will fail on contact with the search
results.

The real gap has two parts, and they are the same gap seen from two sides.

**Gap A — there is no second book.** The credible title in each area is
written by the tool's authors and covers *using* the tool. Nothing teaches
the machinery from the inside: how a quantised weight becomes a different
function, why batching changes the arithmetic, what a KV cache actually
costs in memory bandwidth, why an agent that loops forever does so. That is
precisely the position *The Raw Model* takes in the model-building area, and
it generalises.

**Gap B — the best teaching material is free, and nothing turns it into
something runnable.** The free LLM Training Handbook (46 stars, 23 chapters,
anchored in OPT-175B, Llama 3.1 405B, DeepSeek-V3 and BLOOM), Baseten's
*Inference Engineering* (free, by Philip Kiely), Anthropic's interpretability
chapters, Jurafsky and Martin's SLP3, the Hugging Face course. Each
subfield has an outstanding open textbook and no book.

**Gap C — nothing has the executed-listing property.** In a field where the
median book is six months stale and the median listing does not run, a book
whose listings are re-executed on every build, and whose build fails if an
output moves, is a different kind of object. *The Raw Model* is the only one
in the set, and it is worth defending rather than extending.

## 4. Where to go next

**First: finish *The Raw Model*.** Parts IV (compress and serve) and V (use)
are planned, the toolchain is pinned, and the gate is built. The inference
and serving half of Part IV is the single most valuable thing in the book,
because that is where the credible O'Reilly title stops and the machinery
begins.

**Second book, if there is one.** The strongest demand-to-gap ratio is
**inference and serving, taught from the metal up**: what the hardware
actually does with the weights, measured rather than asserted, with the
same ladder the house already uses. Demand is 137k + 98k + 39k stars and
growing weekly. The credible incumbent covers *operating* vLLM. Nothing
covers *why* it is fast, or what the quantisation cost you in accuracy per
bit.

**Third: the voice agent stack.** Demand 113,941 + 55,759 + 46,292 + 27,164.
The 2026 production architecture is streaming ASR to an LLM to TTS with a
300 ms budget, and no book treats the three stages as one system with one
latency budget. The O'Reilly title covers live voice agents; the gap is the
*audio* side of it.

**Avoid: agents, RAG, and anything that can be titled "An Introduction to
X".** The first is oversupplied, the second is stale, and the third is what
the content farms are publishing.

## 5. Method, and what it does not show

Demand is a proxy. GitHub stars measure developer attention, which is a
reasonable proxy for "will read a technical book" and a poor one for "will
buy". The gap scores are the author's judgement against the published set,
not a measurement. Both are recorded here so that a later reader can
disagree with the reasoning rather than with a conclusion.

What would change the ranking: a list of actual unit sales by title, which
Amazon does not publish, and a dated count of titles per subfield, which
would let the supply column be measured rather than observed.
