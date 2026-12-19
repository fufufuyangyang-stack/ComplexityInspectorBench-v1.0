# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
The base class of the two tasks: what code and problem complexity prediction share.

A task chooses the examples of its test set to send (select), builds the prompt
of each one (build_prompt), and scores the model's answer into a result row
(evaluate); the runner (runner.py) does the rest. Each example is sent
n_samples times (each copy with its "sample" index), so that pass@k can be
reported for k > 1 (see utils.py).

The module has two parts:

1. Settings    PROMPT_VERSION, TINY_PROBLEMS, clean_answer().
2. Base task   ComplexityPredictionTask.
"""

import re
from typing import Any, Dict, List, Optional

from src.tasks.utils import (
    DEFAULT_PASS_ATS,
    aggregate_at_k,
    get_n_samples_for_pass_ats,
    metric_names_at_k,
)


# ===========================================================================
# 1. Settings
# ===========================================================================

# The version of the prompts of both tasks, recorded in the run folder names
# and in eval_params.json; change it with any change of a prompt.
PROMPT_VERSION = "promptv6"

# Problems kept by a smoke test (--tiny): the first ones of the test set.
TINY_PROBLEMS = 5

# One row of a test set
Example = Dict[str, Any]


def clean_answer(text: str) -> str:
    """The answer to classify: the model's text without any <think>...</think> block, stripped."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


# ===========================================================================
# 2. Base task
# ===========================================================================

class ComplexityPredictionTask:
    """
    A complexity prediction task on one test set, for time or space.

    Attributes:
        name: the task, e.g. "code_complexity_prediction" (set by subclasses).
        at_metrics: the metrics reported at k ("pass" gives pass_at_<k>).
        test_set: the test set (.jsonl).
        time_or_space: "time" or "space".
        at_k: the largest k of pass@k, one of DEFAULT_PASS_ATS (1, 2, 5, 10 or 100).
        pass_ats: the k values reported, e.g. [1, 2, 5] for at_k 5.
        n_samples: answers per example: 1 for at_k 1, otherwise 2 * at_k.
        tiny: only the first TINY_PROBLEMS problems (a smoke test).
    """

    name: str = ""
    at_metrics = ["pass"]

    def __init__(self, test_set: str, time_or_space: str, at_k: int = 1, tiny: bool = False, n_samples: Optional[int] = None):
        """
        Args:
            test_set: the test set (.jsonl).
            time_or_space: "time" or "space".
            at_k: the largest k of pass@k: 1, 2, 5, 10 or 100.
            tiny: keep only the first TINY_PROBLEMS problems.
            n_samples: answers per example; by default 1 for at_k 1, otherwise 2 * at_k.

        Raises:
            AssertionError: for an unknown time_or_space or at_k, or too few samples.
        """
        assert time_or_space in ("time", "space"), time_or_space
        assert f"at_{at_k}" in DEFAULT_PASS_ATS, f"at_k must be one of {[int(k[3:]) for k in DEFAULT_PASS_ATS]}, not {at_k}"
        self.test_set = test_set
        self.time_or_space = time_or_space
        self.at_k = at_k
        self.pass_ats = DEFAULT_PASS_ATS[f"at_{at_k}"]
        self.n_samples = get_n_samples_for_pass_ats(n_samples, self.pass_ats)
        assert self.n_samples >= max(self.pass_ats), f"Using pass_ats={self.pass_ats} but n_samples is too low: {self.n_samples}"
        self.tiny = tiny

    @property
    def task_name(self) -> str:
        """The name of the run, used in file names and metric keys, e.g. "code_complexity_prediction/time_tiny_at_1"."""
        return f"{self.name}/{self.time_or_space}{'_tiny' if self.tiny else ''}_at_{self.at_k}"

    # ----- What subclasses define ----------------------------------------------

    def select(self, examples: List[Example]) -> List[Example]:
        """The examples to send, each repeated n_samples times with its "sample" index."""
        raise NotImplementedError

    def build_prompt(self, example: Example) -> str:
        """The prompt of an example."""
        raise NotImplementedError

    def evaluate(self, answer: str, example: Example) -> Dict[str, Any]:
        """The result row of the model's answer to an example (the runner adds "dialog" and "raw")."""
        raise NotImplementedError

    # ----- Metrics -------------------------------------------------------------

    @property
    def metrics(self) -> List[str]:
        """Names of the reported metrics, e.g. ["pass_at_1"] or ["pass_at_1", "pass_at_2", "pass_at_5", "any_pass"]."""
        return metric_names_at_k(
            at_metrics=self.at_metrics,
            n_samples=self.n_samples,
            pass_ats=self.pass_ats,
        )

    def aggregate_metrics(self, metrics: Dict[str, List[Any]]) -> Dict[str, List[Any]]:
        """
        Combine the per-sample results into pass@k values.

        Args:
            metrics: per-sample metric lists, and "raw" (the rows' raw field, with task_id).

        Returns:
            The metrics unchanged if n_samples is 1, otherwise per-example pass@k values.
        """
        if self.n_samples == 1:
            return metrics
        return aggregate_at_k(
            metrics=metrics,
            at_metrics=self.at_metrics,
            n_samples=self.n_samples,
            pass_ats=self.pass_ats,
        )
