# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
pass@k helpers of the tasks.

A task registered as ".../time_at_k" asks n_samples answers per prompt
(get_n_samples_for_pass_ats): 1 for at_1, 2 * max(k) otherwise. The prompts are
duplicated with a "sample" index (batch_duplicate), each answer gets
pass_at_1 = 100 or 0, and the answers of one prompt are combined into pass@k
(aggregate_at_k).

The module has two parts:

1. Sampling     DEFAULT_PASS_ATS, get_n_samples_for_pass_ats(), batch_duplicate().
2. pass@k       pass_at_k(), metric_names_at_k(), aggregate_at_k().
"""

from collections import defaultdict
from copy import copy
from typing import Any, Dict, List, Optional

import numpy as np


# ===========================================================================
# 1. Sampling
# ===========================================================================

# Default pass_ats and other at metrics
DEFAULT_PASS_ATS = {"at_1": [1], "at_2": [1, 2], "at_5": [1, 2, 5], "at_10": [1, 2, 5, 10], "at_100": [1, 10, 20, 50, 100]}


def get_n_samples_for_pass_ats(n_samples: Optional[int], pass_ats: list[int]) -> int:
    """
    Automatically derive n_samples for the given pass_ats.

    Args:
        n_samples: if given, returned as is.
        pass_ats: the k values of pass@k.

    Returns:
        1 for [] or [1], otherwise 2 * max(pass_ats).
    """
    if n_samples is not None:
        return n_samples
    """Return n_samples aligned with the desired pass_ats."""
    if len(pass_ats) == 0:
        return 1
    elif len(pass_ats) == 1 and pass_ats[0] == 1:
        return 1
    else:
        return 2 * max(pass_ats)


def batch_duplicate(examples: List[Dict[str, Any]], n: int) -> List[Dict[str, Any]]:
    """
    Duplicate examples for eventual aggregation with aggregate_at_k().

    Args:
        examples: the examples.
        n: copies per example.

    Returns:
        n shallow copies of each example, in order, with "sample" set to 0..n-1.
    """
    duplicates: List[Dict[str, Any]] = []
    for example in examples:
        for i in range(n):
            duplicates.append(copy(example))
            duplicates[-1]["sample"] = i
    return duplicates


# ===========================================================================
# 2. pass@k
# ===========================================================================

def pass_at_k(n: int, c: int, k: int) -> float:
    """
    Unbiased pass@k estimator from Codex (https://arxiv.org/abs/2107.03374).
    :param n: total number of samples
    :param c: number of correct samples
    :param k: k in pass@$k$

    Returns:
        The probability (in [0, 1]) that at least one of k samples drawn without
        replacement is correct.
    """
    if n - c < k:
        return 1.0
    return 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))


def metric_names_at_k(
    at_metrics: List[str],
    n_samples: int,
    pass_ats: List[int],
    avg_metrics: Optional[List[str]] = None,
) -> List[str]:
    """
    List metrics as computed by aggregate_at_k.

    E.g. at_metrics ["pass"], pass_ats [1, 2], n_samples 4 ->
    ["pass_at_1", "pass_at_2", "any_pass"].

    Args:
        at_metrics: metrics reported at k ("pass").
        n_samples: answers per prompt; "any_<metric>" is listed when > 1.
        pass_ats: the k values.
        avg_metrics: metrics averaged over samples ("avg_<metric>" when n_samples > 1).
    """
    ret: List[str] = []
    for k in pass_ats:
        ret += [f"{metric}_at_{k}" for metric in at_metrics]
    if n_samples > 1:
        ret += [f"any_{metric}" for metric in at_metrics]
    if avg_metrics:
        if n_samples == 1:
            ret += [metric for metric in avg_metrics]
        else:
            ret += [f"avg_{metric}" for metric in avg_metrics]
    return ret


def aggregate_at_k(
    metrics: Dict[str, List[Any]],
    at_metrics: List[str],
    n_samples: int,
    pass_ats: List[int],
    avg_metrics: Optional[List[str]] = None,
) -> Dict[str, List[Any]]:
    """
    Aggregate *_at_1 metrics into *_at_k via pass_at_k().

    Args:
        metrics: per-answer lists: "raw" (the examples, grouped by task_id) and
            "<metric>_at_1" (100 or 0) for every at_metric.
        at_metrics: metrics to aggregate at k.
        n_samples: answers per example.
        pass_ats: the k values.
        avg_metrics: metrics to average over the answers of an example.

    Returns:
        Per-example lists: "<metric>_at_<k>" (in %), "any_<metric>" (100 if any
        answer is correct), and "avg_<metric>".

    Raises:
        AssertionError: if an example does not have exactly n_samples answers.
    """
    if avg_metrics is None:
        avg_metrics = []

    metrics_by_example: Dict[str, Dict[str, List[Any]]] = {
        key: defaultdict(list) for key in (at_metrics + avg_metrics)
    }
    for i, raw in enumerate(metrics["raw"]):
        for m in at_metrics:
            metrics_by_example[m][raw["task_id"]].append(metrics[f"{m}_at_1"][i])
        for m in avg_metrics:
            metrics_by_example[m][raw["task_id"]].append(metrics[m][i])

    metrics_at_k = defaultdict(list)
    for m, by_example in metrics_by_example.items():
        for task_id, results in by_example.items():
            assert n_samples == len(
                results
            ), f"Inconsistent number of samples for example {task_id=}"
            if m in avg_metrics:
                metrics_at_k[f"avg_{m}"].append(np.mean(results))
            else:
                metrics_at_k[f"any_{m}"].append(100 if sum(results) > 0 else 0)
                for k in pass_ats:
                    pk = pass_at_k(len(results), sum(results) / 100, k) * 100
                    metrics_at_k[f"{m}_at_{k}"].append(pk)

    return metrics_at_k
