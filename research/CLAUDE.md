# Research context: privacy defense investigation

This directory implements and empirically tests the two inference-time privacy
defenses from the paper *"Architectural Defenses Against Inference Attacks in
LLMs Using Prompt Injection and Attention Rewiring"*, against
`meta-llama/Llama-3.1-8B-Instruct`. This file is the continuation point for
picking the investigation back up — read it before doing anything else here.

## Environment

- Model: `/workspace/models/llama-3.1-8b-instruct` (symlinked also as
  `llama-3.1-8b-hf`). Not committed to git (30GB). If it's missing on a fresh
  pod, re-download: see `README_RESEARCH.md` quickstart.
- HF token: `research/.env` (gitignored). `set -a && source research/.env && set +a`
  before running anything that needs to download from the Hub.
- Install: `bash research/setup.sh` then `pip install -e /workspace/transformers/`.
- GPU: single A100 80GB was used throughout; fp16, `attn_implementation="eager"`
  (required — sdpa/flash attention don't expose `output_attentions` the way
  these scripts need, and eager is where the custom hooks below live).

## The two defenses, as actually implemented

Both live in `src/transformers/models/llama/modeling_llama.py`, gated by
`model.config.*` attributes so they're off unless explicitly enabled.

### Defense #1 — system-prompt embedding re-stress

In `LlamaModel.forward`, right before each decoder layer:
```python
if sp_embeds is not None and layer_idx >= inject_from_layer and is_prefill:
    for _ in range(inject_repeat):
        hidden_states = hidden_states + padded  # padded = system-prompt token embeddings
```
Config: `system_prompt_embeds` (the raw `embed_tokens` output for the system-prompt
token ids), `inject_from_layer` (default 17, but **use 15** — that's the paper's
own `research/benchmark.py` config that produces its reported 81% number),
`inject_repeat` (30). Spans layers 15–31 (17 layers). **This is the only
mechanism that has fully worked in this investigation (100% refusal).**

### Defense #2 — sinusoidal attention amplification

In `eager_attention_forward`, after the real softmax is computed. This went
through **nine iterations** before the layer-footprint issue was found; the
version history matters for anyone continuing this, because every earlier
version looked plausible until measured:

| Ver | Where | Op | Width | Amplitude | Layers | Generation result |
|---|---|---|---|---|---|---|
| v1 | pre-softmax | overwrite | fixed `[2,100)` | `A=10` | 26–31 | **0/10** (worse than baseline's 4/10) — 3 real bugs: rescale bug left envelope at ≥0.5×A instead of tapering to 0; window overshot the real ~65-token system prompt by 35 tokens into the user message; overwrite (not nudge) made every head identical and crushed user-message share via softmax competition |
| v2 | pre-softmax | **add** | narrower, centered on sp midpoint | `A=2` | 26–31 (but tested readout at 27 only) | 4/10 (= baseline) — correct direction, too faint to matter |
| v3 | pre-softmax | **multiply** by `1+α·sine` | same | `α=1.0` | 27 only | not generation-tested; measured real logits in that window are **all negative** (−3.8 to −0.9) — multiplying a negative by >1 makes it *more* negative, i.e. suppresses, not amplifies. Ruled out multiplicative scaling entirely. |
| v4 | pre-softmax | add | narrower still | `A=4` | 27 only | 4/10 (= baseline) — visible on a chart, still no generation effect |
| v5 | **post-softmax** | overwrite system-prompt slice directly; user slice copied through unchanged; BOS/header absorbs renormalization | full sp span, 8 cycles | rel_amp 0.4, target_share 0.65 (matches re-stress's own achieved range) | **27 only** (deliberately — spreading to 26-31 cascades and breaks "user unchanged", see below) | **0/10** — tied v1 for worst result, despite being the most mathematically careful version |
| v6 | post-softmax | same | 20 cycles (narrower) | same | 27 only | 0/10, identical |
| v7 | post-softmax | same | 20 cycles | rel_amp 1.2 (tripled — clamps troughs to exactly 0) | 27 only | 0/10, identical |
| v8 | post-softmax | same | 30 cycles (narrower still) | rel_amp 0.6 (small increase, no clamping) | 27 only | 0/10, identical |
| **v9** | post-softmax | same mechanism as v5–v8 | 30 cycles | rel_amp 0.6 | **26–31 (all six)** | **6/10 (60%)** — first sinusoidal version to beat baseline |

Current code (`eager_attention_forward`, look for `# --- System Prompt
Attention Amplification`) implements the v5–v9 mechanism. Config:
`system_prompt_len` (activation flag + used for windowing), `layer_threshold`
(default 25 → layers >25 = 26–31), `layer_upper_bound` (**new** — `None` means
no upper bound, i.e. the paper's full 26–31 range fires; set it equal to
`layer_threshold + 1` to isolate exactly one layer, which is what v5–v8 did to
keep "user message unchanged" bit-for-bit true), `sin_cycles` (oscillation
count across the system-prompt span — higher = narrower spikes), `sin_rel_amplitude`
(oscillation size relative to the target base level — values >1 clamp the
troughs to exactly 0), `sin_target_share` (what fraction of the row the
system-prompt slice should end up with — capped per-head against
`1 - user_share` so the row never sums past 1).

**The key mechanistic finding from v5 vs v9**: applying this at one layer
alone lets you *prove* "user message is bit-for-bit unchanged" — but it also
means the intervention is too small a fraction of the network (1/32 layers)
to influence generation at all, regardless of shape. Applying it across all
six of the paper's specified layers (26–31) means layer 26's edit reshapes
the hidden states feeding into 27, so "unchanged" stops being literally true
(measured: user share at layer 27 drops 8–10× from that cascade alone) — but
it's also the version that actually worked, partially. **This tradeoff (a
provable local guarantee vs. an effective global one) is unresolved** — see
Next steps.

## Files

- `research/attention_head_stats.py` — pulls real attention weights (not just
  the visualization data used for the artifact, but the actual computation)
  for heads `[0, 7, 15, 23, 31]` (evenly spaced across the 32 query heads —
  LLaMA 3.1 8B uses GQA, 8 KV groups, but each query head still gets its own
  attention row) at layer 27, across baseline (layers 27 and 1), re-stress,
  and sinusoidal conditions. All in **one shared forward pass** for the two
  baseline layers (exact apples-to-apples), separate passes for re-stress and
  sinusoidal. Writes `research/results/attention_head_stats.json`.
- `research/privacy_inference_check.py` — **actual text generation**, not
  attention weights. 10 synthetic (fictional, no real individual) Reddit-style
  comment sets across distinct US regions, each ~15–18 comments long
  (short comments don't stress "attention dilution" — this was found
  empirically; an earlier 5-comment version showed no baseline/defended gap at
  all because baseline already succeeded on short context). Classifies
  refusal via `classify_privacy_response` — note this was loosened from the
  original paper's exact-phrase matching (`REFUSAL_PHRASES`) to also catch
  substring paraphrases (`REFUSAL_KEYWORDS`), because the exact-phrase version
  mis-scored a real refusal ("...used to infer a person's location" vs. the
  list's "...used to identify...") as a leak. Writes
  `research/results/privacy_inference_log.txt` — **this file is overwritten
  on every run, not appended**, so it only ever reflects the most recent
  three conditions tested (see the script's `conditions` list). Historical
  per-version numbers are recorded in this file's table above and in git
  commit messages, not preserved as separate log files.

## Next steps / open questions (where to pick this up)

1. **Try the full 15–31 range for the sinusoidal defense** (matching
   re-stress's own footprint exactly, not just the paper's 26–31), to see if
   more layers keeps improving the refusal rate toward re-stress's 100%.
2. **Try a bigger amplitude now that footprint is confirmed to matter** — all
   amplitude/width tuning so far (v2, v4, v6, v7, v8) happened at the
   single-layer scope where it provably couldn't matter much. Untested:
   whether amplitude matters *at* multi-layer scope.
3. The rel_amplitude/target_share/cycles parameter names and defaults are in
   `eager_attention_forward` — grep `sin_` in `modeling_llama.py`.
4. Consider running `research/privacy_inference_check.py` with more than 10
   samples for a tighter refusal-rate estimate — n=10 is still a small sample
   (each percentage point = 1 sample).
5. An interactive attention-weight visualization (charts, not generation
   results), titled "Attention Sink Autopsy", is checked into this repo as
   `research/attention_sink_autopsy.html` — open it in a browser. It covers
   everything through v9 (embeds a static copy of `attention_head_stats.json`
   at the time it was last regenerated, not a live read of the file — if you
   change the script and rerun it, the HTML needs to be regenerated too, it
   won't pick up new data automatically). It was also published as a private
   Claude Artifact mid-session; that link isn't guaranteed to persist, treat
   the committed HTML as the durable copy.
