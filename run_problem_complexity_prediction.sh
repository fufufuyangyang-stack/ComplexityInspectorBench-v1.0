#!/usr/bin/env bash
# Problem complexity prediction: the model sees a problem description only, and
# answers with the best time or space complexity a solution can achieve.
#
# Usage:
#   [settings] bash run_problem_complexity_prediction.sh <experiment> <model> [time|space|both]
#
# Examples:
#   TINY=1 bash run_problem_complexity_prediction.sh smoke gpt-4o-mini time
#   bash run_problem_complexity_prediction.sh llm4code-v6 gpt-5-mini
#   PROVIDER=anthropic EFFORT=high MAX_TOKENS=64000 bash run_problem_complexity_prediction.sh llm4code-v6 claude-sonnet-5
#   PROVIDER=openrouter SERVED_BY=venice/fp8 bash run_problem_complexity_prediction.sh llm4code-v6 qwen/qwen3-coder
#
# Test sets: data/round_2/problem_{time,space}_complexity_test_set.jsonl (one row per problem,
# built from the solution test sets, see data/round_2/README.md; "best" in the run folder name). The
# score (pass@k) is saved in temp_results.json; after each subtask, pass@1 is printed with a
# breakdown of the answers against the best known complexity (equivalent, lower, higher,
# unknown, parse error, unsupported).

set -eo pipefail

TASK=problem
SET_TAG=best

# pass@1 and how the answers compare with the best known complexity
run_scores() {
    python -u src/tasks/metrics/score_problem_run.py "$4"
}

source "$(dirname "$0")/run_common.sh"
