# Run log
One entry per real run (not smoke re-runs). Newest at the bottom.

| Date | Run name | Config | What / why | Headline result | Notes |
|---|---|---|---|---|---|
| 2026-12-06 | smoke | configs/smoke.yaml | pipeline smoke test (handoff 001): 7 methods × {gsm_hard, mmlu_pro} × 5 items, 550 calls | 0 errors; final unparseable 1/70; 22/550 calls hit max_tokens (all on mmlu_pro/test/4090) | n=5, accuracies meaningless; 601 s at c=8 |
| 2026-12-06 | _throughput_c{8,16,32} | scratch configs (sc9 + debate3x3 qwen27b, 10 items, 180 calls each) | throughput test for Phase 2 planning | ~47 / 78 / 171 calls/min to 90% completion; 0 retries, 0 429s | wall time dominated by one slow item's 3 sequential debate rounds |
| 2026-12-06 | main | configs/main.yaml via scripts/run_main.sh (P1→P2→P3) | main matrix (handoff 004): 18 methods × {gsm_hard, mmlu_pro} × n=150; 36,541 uncached calls; 12:24–17:38 | QA pass (5,400 items, 0 errors, 0 pairing mismatches, no model drift). Pooled acc: debate−refl within ±1.3 pts for every team (all McNemar p ≥ 0.29); SC@9 ≥ debate for every homogeneous team; mixed debate 83.3 vs gptoss×3 78.0 (+5.3, p<0.001), vs gemma31b×3 84.3 (−1.0) | P3 thinking-ON: 7 items timed out (600 s × 7 attempts), fixed by one re-run at 17:10; thinking-ON truncation 3.5–5.4% of steps at 16k. MMLU-Pro n=150 is easier than the pilot's 30 items (acc 87–90%). Two restarts (14:31, 15:24); the 12:24–14:31 stdout log was overwritten. QA: results/summary/main_qa.md |
