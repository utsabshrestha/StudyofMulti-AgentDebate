# Run log
One entry per real run (not smoke re-runs). Newest at the bottom.

| Date | Run name | Config | What / why | Headline result | Notes |
|---|---|---|---|---|---|
| 2026-12-06 | smoke | configs/smoke.yaml | pipeline smoke test (handoff 001): 7 methods × {gsm_hard, mmlu_pro} × 5 items, 550 calls | 0 errors; final unparseable 1/70; 22/550 calls hit max_tokens (all on mmlu_pro/test/4090) | n=5, accuracies meaningless; 601 s at c=8 |
| 2026-12-06 | _throughput_c{8,16,32} | scratch configs (sc9 + debate3x3 qwen27b, 10 items, 180 calls each) | throughput test for Phase 2 planning | ~47 / 78 / 171 calls/min to 90% completion; 0 retries, 0 429s | wall time dominated by one slow item's 3 sequential debate rounds |
