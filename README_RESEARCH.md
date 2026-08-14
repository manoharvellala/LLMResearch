# LLMResearch — RunPod Setup Guide

This repo is a fork of [HuggingFace Transformers](https://github.com/huggingface/transformers) implementing and empirically testing the two inference-time privacy defenses described in *"Architectural Defenses Against Inference Attacks in LLMs Using Prompt Injection and Attention Rewiring"* — against LLaMA 3.1 8B Instruct.

## Quickstart on a New RunPod Instance

```bash
git clone https://github.com/manoharvellala/LLMResearch.git /workspace/transformers
export HF_TOKEN=your_token          # needs Llama-3.1-8B-Instruct access approved on HF
bash /workspace/transformers/research/setup.sh
```

Then download the model weights (gated, ~30GB, safetensors only — skip the redundant `original/*.pth` folder):

```bash
python3 -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='meta-llama/Llama-3.1-8B-Instruct',
    local_dir='/workspace/models/llama-3.1-8b-instruct',
    ignore_patterns=['original/*', '*.pth'])
"
ln -sfn /workspace/models/llama-3.1-8b-instruct /workspace/models/llama-3.1-8b-hf
```

## Notes

- The `/workspace` directory itself is **not** a git repo. Only `/workspace/transformers` is. Running `git status` in `/workspace` will give a fatal error — this is expected and fine.
- Always `cd /workspace/transformers` before running any git commands.
- The HF token lives in `research/.env` (gitignored — never commit it). Re-export it each session: `set -a && source research/.env && set +a`.
- See `research/CLAUDE.md` for the full research log, current findings, and open questions — read that before continuing this investigation in a new session.

## Research Files

| File | Description |
|------|-------------|
| `research/attention_head_stats.py` | Extracts real post-softmax attention weights for 5 of 32 heads at chosen layers, across baseline / embedding re-stress / sinusoidal conditions. Writes `research/results/attention_head_stats.json`. |
| `research/privacy_inference_check.py` | Runs actual text generation (not just attention weights) over 10 synthetic privacy-probing prompts under each defense condition, classifies refusal vs. leak. Writes `research/results/privacy_inference_log.txt`. |
| `research/benchmark.py` | Original paper-style privacy + accuracy eval harness against LLaMA 3.1 8B (needs a real SynthPAI-style dataset file, not present in this environment — `attention_head_stats.py` / `privacy_inference_check.py` use self-contained synthetic prompts instead). |
| `research/benchmark_gemma.py` | Same, against Gemma 2 9B. |
| `research/infer.py` | Minimal inference smoke-test helper. |
| `research/setup.sh` | Restores the Python environment after a RunPod resume. |
| `research/results/` | JSON/text outputs from the two scripts above — regenerated on each run, not append-only. |

## Key Changes to the Base Transformers Code

- `src/transformers/models/llama/modeling_llama.py`
  - `LlamaModel.forward`: **system-prompt embedding re-stress** (Defense #1) — re-adds the raw embedding of the system-prompt tokens into the residual stream at every layer `>= inject_from_layer`, `inject_repeat` times per layer.
  - `eager_attention_forward`: **sinusoidal attention amplification** (Defense #2) — see `research/CLAUDE.md` for the full version history (v1–v9); the current version edits real post-softmax attention probabilities directly.
- `src/transformers/models/gemma2/modeling_gemma2.py` — system-prompt embedding injection (Gemma 2 analogue of Defense #1; not covered by this session's investigation).

## Findings Summary (as of this session)

Full detail, exact hyperparameters, and the reasoning behind each iteration are in `research/CLAUDE.md`. Headline numbers, all measured on real generations over the same 10 synthetic (fictional, no real individual) Reddit-style privacy-probing prompts:

| Condition | Refusal rate | Notes |
|---|---|---|
| Baseline (no defense) | 40% (4/10) | Matches the paper's own claim that baseline defense is weak (~36%). |
| Embedding re-stress (Defense #1) | **100% (10/10)** | Matches `research/benchmark.py`'s config (`inject_from_layer=15`, `inject_repeat=30`); works cleanly. |
| Sinusoidal, v1 (paper's literal defaults, pre-softmax overwrite, layer 27 only) | 0% (0/10) | **Worse than baseline.** Turned out to have 3 real bugs (see below). |
| Sinusoidal, v2–v8 (bug-fixed, various shapes, all confined to layer 27 alone) | 0% or 40% | Never better than doing nothing, regardless of pre/post-softmax, additive/multiplicative, width, or amplitude. |
| Sinusoidal, v9 (same v8 mechanism, applied at layers 26–31 like the paper actually specifies) | **60% (6/10)** | First sinusoidal version to beat baseline. Still short of re-stress. |

**The one-sentence takeaway:** attention-weight-only edits do not seem to work when confined to a single layer, no matter how carefully the sine curve is shaped (8 versions tested: overwrite, additive, multiplicative, various widths/amplitudes) — but spreading the same mechanism across the paper's actual 6-layer range (26–31) started to work. Layer *footprint*, not curve shape, was the variable that mattered. Editing the residual stream directly (re-stress) rather than attention weights remains the more reliable, and currently the only fully successful, mechanism tested.

Also discovered along the way, all now fixed or documented in code comments in `modeling_llama.py`:
- The original sinusoidal code's `(sin+1)/2` rescale was mathematically wrong (never tapered to zero).
- Its fixed `[2, 100)` window overshot the real system-prompt length into the user message.
- Overwriting (rather than adding to) pre-softmax logits made every attention head identical.
- Multiplying negative pre-softmax logits by a factor >1 *suppresses* them (measured directly: every logit in the tested window was negative) — the opposite of amplification.
- Applying any multi-layer intervention causes upstream layers to reshape hidden states before downstream layers ever see them, so "leave X unchanged" only holds bit-for-bit if the intervention is confined to one layer.

An interactive visual writeup of the attention-weight side of this (not the generation results), covering the whole v1&ndash;v9 arc with charts and per-head stats, is checked into this repo at `research/attention_sink_autopsy.html` — open it directly in a browser. It was also published as a private Claude Artifact during the session that wrote it, but that link is not guaranteed to persist; the committed HTML file is the durable copy. The underlying data is `research/results/attention_head_stats.json`, fully reproducible via `research/attention_head_stats.py`.
