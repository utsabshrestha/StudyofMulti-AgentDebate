# DESIGN — Cost-Matched Multi-Agent Debate with Heterogeneous Open-Weight LLMs

**Owner:** orchestrator. Workers implement this; they do not change it. If something here is wrong or
impossible, say so in your handoff report under "Proposed design changes".

Working title: *"Does Diversity Rescue Debate? A Cost-Matched Study of Multi-Agent Debate with Heterogeneous Open-Weight LLMs"*

---

## 1. Research questions

| RQ | Question | Hypothesis (from literature) |
|---|---|---|
| RQ1 replication | At equal calls/tokens, does same-model debate beat (a) isolated self-correction + vote and (b) self-consistency voting? | No. Homogeneous debate ≈ or < isolated self-correction, at higher token cost (Bertalanič 2026). |
| RQ2 diversity | Do mixed-model teams reduce conformity and beat the homogeneous teams of their members? | Partly. Diversity drives debate success (Wu 2025; Estornell 2024), but a weak member may drag the team down. |
| RQ3 scale / thinking | Does debate behave differently with larger models or with thinking mode on? | Stronger/reasoning agents are less likely to be talked out of correct answers (less contextual fragility). |
| RQ4 cheap fix (secondary) | Does an "evidence-required" update rule reduce harmful flips? | Fewer correct→wrong flips; a smaller drop in wrong→correct fixes. |

## 2. Models (verified live on NRP 2026-12-06)

All NRP models are "thinking" models. `thinking: false` (→ `chat_template_kwargs.enable_thinking=false`) works on
qwen3-small, gemma-small, and gemma. It does NOT work on gemma-small-e4b. gpt-oss uses `reasoning_effort` instead.

| Alias (suggested) | NRP id | Served model | Tier | Thinking off? |
|---|---|---|---|---|
| gemma4b  | gemma-small-e4b   | google/gemma-4-E4B-it                 | small (~4B eff.) | ✗ (always thinks) |
| gemma12b | gemma-small       | google/gemma-4-12B-it (QAT w4a16)     | small | ✓ |
| qwen27b  | qwen3-small       | Qwen/Qwen3.8-27B-FP8                  | mid   | ✓ |
| gemma31b | gemma             | google/gemma-4-31B-it (QAT w4a16)     | mid   | ✓ |
| gptoss   | gpt-oss           | openai/gpt-oss-120b                   | large | effort low/med/high |
| qwenflash| qwen3             | Qwen/Qwen3.8-Flash-Next-FP8           | large | test |
| dsflash  | deepseek-v4-flash | deepseek-ai/DeepSeek-V4.1-Flash-1017  | large | test |
| glm      | glm-5             | Inferact/GLM-5.3-NVFP4                | large | test |

`kimi` and `minimax-m2` returned errors on 2026-12-06, so don't use them. The catalog rotates: run `scripts/check_nrp.py` before every
batch and keep the `served_model` field (logged automatically) as the ground truth for the paper.

**Optional exact replication:** self-host Qwen2.5-7B-Instruct / Llama-3.1-8B-Instruct with vLLM on an NRP GPU
(`endpoint: selfhost`). Decide after Phase 2.

## 3. Datasets

| Name | Source | Type | Why |
|---|---|---|---|
| gsm_hard | reasoning-machines/gsm-hard (train) | numeric | used by the replicated paper; harder than GSM8K |
| mmlu_pro | TIGER-Lab/MMLU-Pro (test), 10 options | mc (A–J) | used by the replicated paper's "MMLU-Hard" spirit; broad knowledge |
| gsm8k | openai/gsm8k main (test) | numeric | only for small tier / sanity |

- Fixed random sample per (dataset, n, seed), frozen to `data/splits/*.jsonl` and committed.
- **Headroom rule:** a (dataset, model) pair is only informative if single-call accuracy is roughly 30–90%.
  Above ~90% there is no room for debate to help (ceiling effect). Phase 2 checks this.
- Target n = 300 per dataset (minimum 200). Final n is decided in Phase 2 from measured throughput.

## 4. Answer parsing
- numeric: last `#### x` → last `\boxed{x}` → last number. Tolerance 1e-4 relative.
- mc: last `Answer: X` / `Answer: (X)` → last `(X)`; X ∈ A–J.
- Unparseable = wrong for accuracy, but **report the unparseable rate** per method. If it is above 2%, fix the parser or prompt.

## 5. Prompts (implemented in `src/madlab/prompts.py`; quoted verbatim in the paper appendix)
Use no system prompt (behavior differs across models). Present other agents' answers anonymously as "Agent 1", "Agent 2", in agent-index
order, skipping self, with no model names.

**Round 1 (all methods):**
```
{question}
[mc only:] Options:
(A) ...
(B) ...
{FORMAT_NUMERIC | FORMAT_MC}
```
**Reflection, rounds ≥ 2** (multi-turn: user=round-1 prompt, assistant=own previous visible answer, then):
```
Review your solution above carefully for mistakes. If you find an error, correct it; otherwise keep your answer.
{FORMAT}
```
**Debate, rounds ≥ 2** (multi-turn: user=round-1 prompt, assistant=own previous visible answer, then):
```
Here are solutions to the same problem from other agents:

[Agent 1]
{answer}

[Agent 2]
{answer}

Using these solutions as additional information, carefully re-examine your own solution and give an updated answer.
{FORMAT}
```
**Debate `update_rule: evidence`:** the same, but replace the final instruction with:
```
Re-examine your own solution. Change your answer ONLY if you can point to a specific error in your own reasoning;
other agents agreeing or disagreeing is not by itself a reason to change. State the error if you change.
{FORMAT}
```
Only the previous round is shown (short memory). **Never pass hidden reasoning** between agents. Only `content` is shared.

## 6. Methods and cost matching
| type | calls/item | description |
|---|---|---|
| single | 1 | round-1 prompt once |
| self_consistency (k=9) | 9 | 9 independent round-1 samples, plurality vote. Analysis derives SC@k for k=1..9 by sub-sampling |
| self_reflection (3 agents × 3 rounds) | 9 | each agent self-reviews alone; plurality vote over the final round. **The key control: same number of calls as debate, same structure, no peers** |
| debate (3 agents × 3 rounds) | 9 | fully connected, previous-round exchange, plurality vote over the final round |

- Ties: the tied answer from the lowest agent index wins (deterministic). The analysis also reports tie frequency.
- Temperature 0.7 for everything (diversity is needed for voting/debate). `single` = the same distribution as SC sample 1.
- Cost is reported as **calls, prompt tokens, completion tokens** (reasoning tokens are inside completion tokens on NRP).
  Debate is expected to have more *prompt* tokens than reflection at the same number of calls. This is part of the finding.

## 7. Runner and output format
- `uv run python -m madlab.run --config configs/X.yaml [--limit N] [--only NAME...]`
- `results/raw/{run_name}/{dataset}__{method}.jsonl`: one `MethodResult` (asdict) per line, including all `steps`.
- `results/raw/{run_name}/calls.jsonl`: every LLM call (written by LLMClient).
- `results/raw/{run_name}/config.yaml`: a copy of the config used.
- Resumable (skip finished item_ids); per-item errors are recorded, not fatal.
- `results/raw/` is gitignored (large). Summaries go to `results/summary/` (committed).

## 8. Metrics and analysis (Phase 4)
- **Accuracy** with 95% bootstrap CI over items (1,000 resamples). **Paired** comparisons between methods on
  the same items (paired bootstrap of the difference, or McNemar).
- **Accuracy vs. cost** plot: x = mean total tokens per item; SC@k curve plus single points for reflection and debate.
- **Flip analysis** (debate and reflection), per agent, per round transition r-1→r: C→W, W→C, C→C, W→W rates.
- **Conformity:** P(agent switches to its peers' round-(r-1) plurality answer | its own answer differed from it).
- **Oracle gap:** P(some agent was correct at some round, but the final answer is wrong).
- **Unanimity:** P(all agents agree in the final round), and its accuracy when they do and when they don't.

## 9. Experiment phases
| Phase | Content |
|---|---|
| 1 Pipeline | implement everything in §3–§7; smoke test (configs/smoke.yaml) |
| 2 Pilot | n=50: `single` + `sc9` on every candidate model × dataset → headroom + throughput → fix n, tiers, team composition |
| 3a RQ1 | homogeneous teams (gemma12b, qwen27b, gemma31b; thinking off): sc9, refl3x3, debate3x3, debate3x3_evd |
| 3b RQ2 | mixed team(s), e.g. [qwen27b, gemma12b, gemma31b], plus a "similar-strength" mix picked from the pilot |
| 3c RQ3 | the best mid model with thinking on, plus one large model (gpt-oss or a flash model): sc9, refl3x3, debate3x3 |
| 4 Analysis | §8 |
| 5 Paper / 6 Slides | IEEEtran |

Rough load: about 36 calls per item per team (4 methods × 9). 300 items × 2 datasets × 3 teams ≈ 65k calls for 3a alone.
Phase 2 throughput measurements decide whether n stays at 300.

## 10. Open decisions (orchestrator)
- [ ] Final n per dataset (after Phase 2)
- [ ] Which datasets per tier (headroom rule)
- [ ] Composition of the "similar-strength" mixed team
- [ ] Self-host 7–8B models for exact replication? (only if time allows)
