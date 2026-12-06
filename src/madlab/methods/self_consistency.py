"""self_consistency: k independent samples of initial_prompt (agent=i, round=1), final = majority_vote.
Params: model, k, temperature. Run with k=9 once; analysis derives SC@1..9 by sub-sampling. TODO(worker)."""
