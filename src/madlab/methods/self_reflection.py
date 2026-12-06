"""self_reflection ("isolated self-correction" control — the paper's key baseline):
n_agents agents, each: round 1 = initial_prompt; rounds 2..R = reflection_prompt(own previous only).
Agents never see each other. final = majority_vote over round-R answers.
With n_agents=3, rounds=3 it makes exactly the same number of calls as debate 3x3. TODO(worker)."""
