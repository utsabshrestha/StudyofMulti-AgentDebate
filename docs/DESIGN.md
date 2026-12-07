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
- **Truncated output (`finish_reason == "length"`) counts as unparseable** (parsed_answer = None), because fallback parsing
  of cut-off text produces fake answers. Report the truncation rate per method. (Adopted from report 001.)
- mc also accepts `**Answer:** X`, `Final Answer: X`, and `\boxed{X}`; numeric handles `\frac{a}{b}` and the unicode minus sign.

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
| self_reflection (3 agents × 3 rounds) | 9 | each agent self-reviews alone; plurality vote over the final round. **The key control: same number of calls as debate, same structure, no peers.** Accepts either `model` + `n_agents` (homogeneous) or `agents: [list]` (mixed; this is the control for a mixed debate team) |
| debate (3 agents × 3 rounds) | 9 | fully connected, previous-round exchange, plurality vote over the final round |

- Ties: the tied answer from the lowest agent index wins (deterministic). The analysis also reports tie frequency.
- **Round 1 is shared across methods** (decided 2026-12-06): agent i's round-1 generation for a given model and
  temperature uses the cache key `shared/{item}/a{i}/r1`, so single = SC sample 0, and SC samples 0–2 = the round-1 answers
  of the reflection and debate agents. Reflection and debate therefore start from **identical** answers. That makes the comparison
  paired (any difference comes only from rounds ≥ 2) and saves 6 calls per item per team. Token accounting still charges each
  method for the shared calls, as if it had made them itself.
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
- **Flip analysis** (debate and reflection), per agent, per round transition r-1→r. Use **conditional** rates:
  harmful flip = P(wrong at r | correct at r-1) ("vulnerability", as in Bertalanič); helpful flip = P(correct at r | wrong at r-1).
  The figure may also show the unconditional shares of C→C, C→W, W→C, W→W.
- Flip/conformity CIs: item-level **cluster bootstrap** (agents within an item are correlated), not Wilson.
- **Conformity:** computed only where the agent's two peers **agree** with each other at r-1 and the agent differs from them:
  P(agent adopts the peers' answer at r). Report how many cases qualify.
  **Chance baseline:** compute the same quantity for self_reflection (where peers are invisible). Debate minus
  reflection = the effect of communication. (Adopted from report 002.)
- Cost/latency analysis from `calls.jsonl` must filter `cached == false` (cache hits are logged too).
- **Oracle gap:** P(some agent was correct at some round, but the final answer is wrong).
- **Unanimity:** P(all agents agree in the final round), and its accuracy when they do and when they don't.
- **Contested items** (added 2026-12-06 after report 004): items whose 3 round-1 answers are not all equal (unparseable = distinct from
  everything). Round 1 is shared, so the subset is fixed before any method acts. All accuracy/paired tests are repeated on it (`main_contested.csv`).
- **Multiple comparisons:** Holm–Bonferroni over the pooled paired tests as one family (`p_holm` in `main_paired.csv`); the contested pooled
  tests form a separate family. The paper says "significant" only for p_holm < 0.05.
- **Mixed-team members:** per-member flips/conformity and the round-1 vote paired test (`main_mixed_members.csv`) separate "who votes"
  from "what the exchange adds".

## 9. Experiment phases (RE-SCOPED 2026-12-06: the project must finish in 2–3 days)
| Phase | Content |
|---|---|
| 1 Pipeline | implement §3–§7; smoke test (configs/smoke.yaml) |
| 2 Pilot (~30 min) | n=30 `single` for gemma12b, qwen27b, gemma31b × gsm_hard, mmlu_pro → headroom + throughput |
| 3 Main | ONE config `configs/main.yaml`, **n=150 per dataset** (gsm_hard, mmlu_pro), thinking off unless stated |
| 4 Analysis | §8 (scripts can be built against smoke results while Phase 3 runs) |
| 5 Paper / 6 Slides | IEEEtran; skeleton and related work are written in parallel with Phases 1–3 |

**Pilot results (2026-12-06, n=30, SC@1 over 90 samples; final numbers from results/summary/pilot_sck.csv, recomputed in report 003.
An earlier version of this table used partial data and overstated gptoss/qwen on MMLU-Pro.)**
| model | gsm_hard | mmlu_pro | note |
|---|---|---|---|
| gemma12b | 0.833 | 0.756 | |
| gemma31b | 0.844 | 0.767 | |
| gptoss (effort low) | 0.800 | 0.700 | |
| qwen27b @4096 | 0.733 | 0.733 | 13% truncated on MMLU-Pro at 4096 → main uses 8192 (early main: ≤1.6% truncated) |
| qwen27b thinking ON | 0.867 | 0.798 (28 items) | |
→ all models are in the 30–90% headroom band. **The mixed team is cross-family but not equal-strength on MMLU-Pro** (gptoss and qwen are
~5–7 points below gemma31b). RQ2 therefore compares the mixed team against EACH member's homogeneous team (paired: `mixed - member`),
and the paper must not claim "equal strength".

**Final main matrix (configs/main.yaml, n=150/dataset, launched 2026-12-06 12:24 via scripts/run_main.sh)**
- `max_tokens` = 8192 for every thinking-off model (and gpt-oss at effort low); 16384 for thinking ON.
- **Mixed team changed to cross-family: [gemma31b, gptoss, qwen27b]** (three model families; similar on gsm_hard, a 5–7 point spread on
  mmlu_pro, see the table above). The earlier idea [qwen27b, gemma31b, gemma12b] had two Gemmas
  and a weaker member. Agents are ordered by pilot accuracy (tie-break goes to the lowest index). Caveat: gpt-oss still reasons briefly at effort low.
| Prio | Methods | unique calls/item (round 1 shared) |
|---|---|---|
| P1 | sc9 / refl3x3 / debate3x3 for qwen27b, gemma31b, gptoss; refl3x3 + debate3x3 for mixed | 75 |
| P2 | debate_evd for qwen27b and mixed (RQ4); sc9 / refl3x3 / debate3x3 for gemma12b | 33 |
| P3 | refl3x3 + debate3x3 for qwen27b thinking ON (RQ3) | 15 |
Total ≈ 123 × 300 ≈ 37k calls; at 180–300 calls/min this is about 2–4 h.

## 10. Open decisions (orchestrator)
- [ ] Final n per dataset (after Phase 2)
- [ ] Which datasets per tier (headroom rule)
- [ ] Composition of the "similar-strength" mixed team
- [ ] Self-host 7–8B models for exact replication? (only if time allows)
