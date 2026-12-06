"""debate: agents = list of model aliases (repeat an alias for a homogeneous team), rounds R.
Round 1 = initial_prompt per agent (independent). Rounds 2..R: each agent gets debate_prompt with its own
round r-1 visible answer + all OTHER agents' round r-1 visible answers (fully connected, previous round only).
All agents in a round run concurrently. final = majority_vote over round-R answers.
Params: agents, rounds, temperature, update_rule ("default"|"evidence"). TODO(worker)."""
