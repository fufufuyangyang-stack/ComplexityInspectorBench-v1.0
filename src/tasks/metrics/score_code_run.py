# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Scores of the Complexity Prediction task, aggregated per problem.

Each result row is one sample of one solution, already judged by the task
(pass_at_1 = 100 or 0, see src/tasks/code_complexity_prediction.py). Rows are
grouped into solutions, and solutions into problems (BigO(Bench) chose at least
two solutions per problem, with different ground-truth complexities; after the
round-2 label corrections two of them may share one, and round 3 leaves some
problems with a single solution). Reported metric:

  pass@k: the average over problems of the average pass@k of their solutions,
          so that problems with many solutions do not weigh more.

Usage:
  python src/tasks/metrics/score_code_run.py \
      --results_file_path <eval_results/code_complexity_prediction/....jsonl> \
      --dump_dir <dir> --test_set_file_path <test set .jsonl> \
      --time_or_space time --at_k 1

The module has three parts:

1. Loading results  Solution, load_solutions(), group_by_problem().
2. Metrics          compute_metrics(): pass@k.
3. Entry point      main(): checks the coverage of the test set and saves the scores.
"""

import collections
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
from fire import Fire

script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(script_dir, "../../../"))

from src.complexity.complexity_classes import Complexity, classify
from src.tasks.runner import read_jsonl
from src.tasks.utils import pass_at_k


# ===========================================================================
# 1. Loading results
# ===========================================================================

@dataclass
class Solution:
    """All samples of one solution of a problem, with its ground-truth complexity."""

    problem_name: str
    truth: Complexity
    passes: Dict[int, float] = field(default_factory=dict)  # sample index -> 100 or 0

    def pass_at(self, k: int) -> float:
        """Unbiased pass@k (in %) over this solution's samples."""
        n = len(self.passes)
        c = sum(1 for v in self.passes.values() if v == 100)
        return 100.0 * pass_at_k(n, c, k)


def load_solutions(results_file_path: str) -> Dict[str, Solution]:
    """
    Group the result rows by solution.

    Args:
        results_file_path: the .jsonl written by the evaluation run.

    Returns:
        {task_id: Solution}, with every sample of the solution.

    Raises:
        AssertionError: if rows of one solution disagree on the problem or the ground truth,
            if a sample appears twice, or if a ground truth is not a legal complexity.
    """
    solutions: Dict[str, Solution] = {}
    for row in read_jsonl(results_file_path):
        task_id, sample = row["raw"]["task_id"], row["raw"].get("sample", 0)
        truth = classify(row["true_complexity"]["expression"])
        assert truth.is_legal, f"ground truth of {task_id} is not a legal complexity: {row['true_complexity']}"
        assert row["pass_at_1"] in (0, 100), f"unexpected pass_at_1 {row['pass_at_1']} for {task_id}"
        solution = solutions.setdefault(task_id, Solution(row["problem_name"], truth))
        assert solution.problem_name == row["problem_name"] and solution.truth.same_as(truth), f"inconsistent rows for {task_id}"
        assert sample not in solution.passes, f"sample {sample} of {task_id} appears twice"
        solution.passes[sample] = row["pass_at_1"]
    return solutions


def group_by_problem(solutions: Dict[str, Solution]) -> Dict[str, List[Solution]]:
    """
    Group solutions by problem.

    Raises:
        AssertionError: if the solutions of a problem have different numbers of samples.
    """
    problems: Dict[str, List[Solution]] = collections.defaultdict(list)
    for solution in solutions.values():
        problems[solution.problem_name].append(solution)
    for name, sols in problems.items():
        assert len({len(s.passes) for s in sols}) == 1, f"{name}: solutions have different numbers of samples"
    return problems


# ===========================================================================
# 2. Metrics
# ===========================================================================

def compute_metrics(problems: Dict[str, List[Solution]], k: int) -> Dict[str, float]:
    """
    Compute pass@k (in %), averaged over problems.

    Args:
        problems: {problem_name: its solutions}.
        k: the k of pass@k; at most the number of samples per solution.
    """
    pass_values = [np.mean([s.pass_at(k) for s in sols]) for sols in problems.values()]
    return {f"pass_at_{k}": float(np.mean(pass_values))}


# ===========================================================================
# 3. Entry point
# ===========================================================================

def main(
    results_file_path: str,
    dump_dir: str,
    test_set_file_path: str,
    time_or_space: str,
    at_k: int = 1,
):
    """
    Compute the scores of one evaluation run and save them to <dump_dir>/postprocessed_results.json.

    Args:
        results_file_path: the .jsonl written by the evaluation run.
        dump_dir: where postprocessed_results.json is written.
        test_set_file_path: the test set the run used, to check its coverage.
        time_or_space: "time" or "space".
        at_k: report pass@1 and, if larger, pass@at_k as well.
    """
    assert time_or_space in ("time", "space")
    solutions = load_solutions(results_file_path)
    problems = group_by_problem(solutions)

    test_set = read_jsonl(test_set_file_path)
    expected = {(row["problem_name"], classify(row[f"{time_or_space}_complexity_inferred"]).expression) for row in test_set}
    covered = {(s.problem_name, s.truth.expression) for s in solutions.values()}
    assert covered <= expected, "the results contain solutions that are not in the test set"
    if covered != expected:
        print("\n!!Careful: the model has not generated results on the entire test set, so results will be partial\n")
    print(f"\nGenerating results on {len(problems)} problems\n")

    results = {}
    for k in sorted({1, at_k}):
        metrics = compute_metrics(problems, k)
        print(f" pass@{k}: {round(metrics[f'pass_at_{k}'], 1)} ")
        results.update({f"task/code_complexity_prediction/{time_or_space}/{name}": v for name, v in metrics.items()})

    # Overwritten, so that no score of an earlier version of this script is left in the file
    with open(os.path.join(dump_dir, "postprocessed_results.json"), "w") as f:
        json.dump(results, f, indent=4)


if __name__ == "__main__":
    Fire(main)
