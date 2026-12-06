#!/usr/bin/env bash
# Runs configs/main.yaml in priority order (P1 -> P2 -> P3). Every stage is resumable: just re-run this script.
# caffeinate keeps the Mac awake while it runs. Progress: tail -f results/raw/main_stdout.txt
set -u
cd "$(dirname "$0")/.."
CFG=configs/main.yaml
P1="sc9_qwen27b refl3x3_qwen27b debate3x3_qwen27b sc9_gemma31b refl3x3_gemma31b debate3x3_gemma31b sc9_gptoss refl3x3_gptoss debate3x3_gptoss refl3x3_mixed debate3x3_mixed"
P2="debate3x3_qwen27b_evd debate3x3_mixed_evd sc9_gemma12b refl3x3_gemma12b debate3x3_gemma12b"
P3="refl3x3_qwen27b_think debate3x3_qwen27b_think"
for stage in P1 P2 P3; do
  echo "===== $stage start $(date) ====="
  caffeinate -i uv run python -m madlab.run --config "$CFG" --only ${!stage}
  echo "===== $stage end $(date) exit=$? ====="
done
echo "===== ALL DONE $(date) ====="
