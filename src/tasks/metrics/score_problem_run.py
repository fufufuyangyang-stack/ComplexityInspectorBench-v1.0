"""
The answers of a problem complexity prediction run against the best known complexity.

Prints pass@1 (the share of answers equivalent to the best known complexity) and how
many answers are equivalent, lower, higher, incomparable, unknown, a parse error or unsupported
(the predicted_vs_best field of the result rows, see src/tasks/problem_complexity_prediction.py).
run_problem_complexity_prediction.sh calls it after each subtask.

Usage (from the project root):
    python src/tasks/metrics/score_problem_run.py <eval_results/problem_complexity_prediction/....jsonl>
"""

import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # the project root

from src.tasks.runner import read_jsonl  # noqa: E402

OUTCOMES = ["equivalent", "lower", "higher", "incomparable", "unknown", "parse error", "unsupported"]


def main(results_file: str) -> None:
    """Print pass@1 and the breakdown of the answers of one results file."""
    rows = read_jsonl(Path(results_file))
    n_problems = len({row["problem_id"] for row in rows})
    print(f"pass@1: {sum(row['pass_at_1'] for row in rows) / len(rows):.1f} ({len(rows)} answers, {n_problems} problems)")
    counts = collections.Counter(row["predicted_vs_best"] for row in rows)
    print("answers vs best known: " + ", ".join(f"{outcome} {counts[outcome]}" for outcome in OUTCOMES))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
