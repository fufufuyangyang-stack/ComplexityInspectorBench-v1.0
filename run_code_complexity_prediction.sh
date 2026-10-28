#!/usr/bin/env bash
# Code complexity prediction: the model sees a problem description and one human
# solution, and answers with the time or space complexity of that solution.
#
# Usage:
#   [settings] bash run_code_complexity_prediction.sh <experiment> <model> [time|space|both]
#
# Examples:
#   TINY=1 bash run_code_complexity_prediction.sh smoke gpt-4o-mini time
#   bash run_code_complexity_prediction.sh llm4code-v6 gpt-5-mini
#   PROVIDER=anthropic EFFORT=high MAX_TOKENS=64000 bash run_code_complexity_prediction.sh llm4code-v6 claude-sonnet-5
#   PROVIDER=openrouter SERVED_BY=venice/fp8 bash run_code_complexity_prediction.sh llm4code-v6 qwen/qwen3-coder
#
# Test sets: data/round_2/code_{time,space}_complexity_test_set.jsonl (one row per solution;
# "cleaned" in the run folder name, a name that predates the cleaning rounds). After each subtask, the per-problem pass@k is printed and
# saved in postprocessed_results.json.

set -eo pipefail

TASK=code
SET_TAG=cleaned

# Per-problem scores: pass@k averaged over the solutions of each problem, then over problems
run_scores() {
    python -u src/tasks/metrics/score_code_run.py \
        --results_file_path "$4" \
        --dump_dir "$3" \
        --test_set_file_path "$2" \
        --time_or_space "$1" \
        --at_k "$AT_K"
}

source "$(dirname "$0")/run_common.sh"
