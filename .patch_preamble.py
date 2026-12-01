#!/usr/bin/env python3
import re, pathlib
p = pathlib.Path("/workspace/ai-handbook/source/preamble.tex")
t = p.read_text(encoding="utf-8")
t = t.replace("Moon Slice \u2014 preamble", "The Raw Model \u2014 preamble")
t = re.sub(r"github\.com/lordxmen2k/[A-Za-z0-9\-]+",
           "github.com/lordxmen2k/The-Raw-Model", t)
t = re.sub(r"  pdftitle=\{[^}]*\},",
  "  pdftitle={The Raw Model: A Handbook for Building Language Models From Bytes to Endpoints},", t)
t = re.sub(r"  pdfsubject=\{[^}]*\}\s*,",
  "  pdfsubject={One model, built in public from raw bytes to a served endpoint, with every listing executed: the hardware ladder from a laptop CPU to a cluster, the training core, post-training, quantisation, and the agent and API layer} ,", t)
t = re.sub(r"  pdfkeywords=\{[^}]*\},",
  "  pdfkeywords={large language models; LLM training; pretraining; fine-tuning; post-training; RLHF; DPO; GRPO; RLVR; distillation; tokenizer; BPE; Muon; loss spikes; FP8; data parallelism; tensor parallelism; FSDP; MFU; scaling laws; LoRA; PEFT; quantization; GGUF; llama.cpp; vLLM; speculative decoding; retrieval-augmented generation; AI agents; tool use; model serving; nanoGPT; Hugging Face; PyTorch; NumPy},", t)
assert "The Raw Model \u2014 preamble" in t, "header not patched"
assert "The-Raw-Model" in t, "repo not patched"
p.write_text(t, encoding="utf-8")
print("preamble adapted")
for i, ln in enumerate(t.split("\n"), 1):
    if "pdftitle" in ln or "pdfsubject" in ln or "The Raw Model \u2014 preamble" in ln:
        print("  line %d: %s" % (i, ln.strip()[:120]))
