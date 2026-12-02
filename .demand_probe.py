#!/usr/bin/env python3
import json, urllib.request

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Chrome/126.0 Safari/537.36",
      "Accept": "application/vnd.github+json"}

def stars(repo):
    try:
        req = urllib.request.Request("https://api.github.com/repos/" + repo, headers=UA)
        with urllib.request.urlopen(req, timeout=25) as r:
            d = json.loads(r.read().decode())
        return d.get("stargazers_count", 0), d.get("pushed_at", "")[:10]
    except Exception as e:
        return None, str(e)[:40]

GROUPS = [
    ("AGENTS", ["langchain-ai/langchain", "microsoft/autogen",
                 "crewAIInc/crewAI", "openai/openai-agents-python",
                 "All-Hands-AI/OpenHands", "Aider-AI/aider",
                 "cline/cline", "SWE-agent/SWE-agent",
                 "anthropics/claude-code"]),
    ("RAG / CONTEXT", ["run-llama/llama_index", "chroma-core/chroma",
                       "qdrant/qdrant", "weaviate/weaviate",
                       "microsoft/semantic-kernel", "facebookresearch/faiss"]),
    ("INFERENCE / SERVING", ["vllm-project/vllm", "sgl-project/sglang",
                             "huggingface/text-generation-inference",
                             "ggml-org/llama.cpp", "ray-project/ray",
                             "triton-inference-server/server"]),
    ("EVALUATION", ["EleutherAI/lm-evaluation-harness", "promptfoo/promptfoo",
                    "explodinggradients/ragas", "confident-ai/deepeval",
                    "openai/evals", "GiskAI/AutoEval"]),
    ("SECURITY", ["NVIDIA/garak", "protectai/modelscan",
                  "microsoft/AI-Red-Team-Playground-Labs",
                  "centerforaisafety/HarmBench", "protectai/llm-guard"]),
    ("MLOPS", ["mlflow/mlflow", "kubeflow/kubeflow", "iterative/dvc",
               "bentoml/BentoML", "PrefectHQ/prefect"]),
    ("SPEECH / AUDIO", ["openai/whisper", "ggerganov/whisper.cpp",
                         "SYSTRAN/faster-whisper", "coqui-ai/TTS",
                         "facebookresearch/speechbrain"]),
    ("MULTIMODAL", ["openai/CLIP", "openai/whisper", "huggingface/diffusers",
                    "facebookresearch/segment-anything"]),
    ("INTERPRETABILITY", ["TransformerLensOrg/TransformerLens",
                          "pytorch/captum", "AlessandroZ/LaNCA",
                          "ndifdocker/inspect-ai"]),
    ("SYNTHETIC DATA", ["huggingface/distilabel", "zou-group/TextGrad",
                         "yizhongw/self-instruct", "GAIR-NLP/Prompt2Model"]),
]

for name, repos in GROUPS:
    print("===", name)
    for r in repos:
        s, pushed = stars(r)
        if s is None:
            print("   %-46s ERROR %s" % (r, pushed))
        else:
            print("   %-46s %8s   pushed %s" % (r, format(s, ","), pushed))
