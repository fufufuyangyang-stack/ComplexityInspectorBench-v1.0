# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Running one task on a model: from the test set to the result rows and their averaged metrics.

run_task() reads the test set, gives every example an id (task_id), lets the task
select the examples to send, skips those answered before an interruption, sends
the others to the model in parallel threads, scores each answer as it arrives,
and appends its result row to a partial file. When every example has a row, the
partial file is merged into the final results file. A progress line is printed after
every answer, e.g. "code_complexity_prediction/time_at_1: 111/640 answers (17%), ...".

    <dump_dir>/eval_results/<task name>-<test set>/0.jsonl   partial rows, while the run is in progress
    <dump_dir>/eval_results/<task name>-<test set>.jsonl     the final results file

e.g. eval_results/code_complexity_prediction/time_tiny_at_1-code_time_complexity_test_set.jsonl.
If the final results file exists, nothing is sent: the metrics are computed from it.
A request that got no answer (every attempt failed, see src/models/) gets no row,
and run_task raises MissingRowsError; running it again sends only the missing requests.

The module has three parts:

1. Examples and rows  read_jsonl(), task_id(), result_row() (the format of BigO(Bench)'s rows).
2. Result files       the partial and final files, reloading, merging.
3. Running a task     run_task(), its progress lines, and compute_metrics().
"""

import json
import shutil
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import md5
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from src.tasks.base_task import ComplexityPredictionTask, Example


# ===========================================================================
# 1. Examples and rows
# ===========================================================================

def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """The JSON objects of a .jsonl file, one per line."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def task_id(example: Example) -> str:
    """
    The id of a test-set row: the md5 hash of its contents, as BigO(Bench)'s harness
    computed it, so that result rows keep the same ids and old partial files resume.
    """
    def make_hashable(o):
        """A hashable, order-independent version of o: lists and dicts become sorted tuples."""
        if isinstance(o, (tuple, list)):
            return tuple((make_hashable(e) for e in o))
        if isinstance(o, dict):
            return tuple(sorted((k, make_hashable(v)) for k, v in o.items()))
        if isinstance(o, (set, frozenset)):
            return tuple(sorted(make_hashable(e) for e in o))
        return o

    hasher = md5()
    hasher.update(repr(make_hashable(example)).encode())
    return hasher.hexdigest()


def _message(source: str, body: str) -> Dict[str, Any]:
    """One message of a row's dialog, in the format of BigO(Bench)'s MessageV2."""
    return {"source": source, "version": "message_v2", "body": body, "destination": None, "eot": True, "metadata": None, "ipython": False}


def result_row(task: ComplexityPredictionTask, example: Example, prompt: str, answer: str) -> Dict[str, Any]:
    """
    The result row of an answer: the task's fields (task.evaluate), then "dialog"
    (the prompt and the answer) and "raw" (the example's task_id and sample index).
    """
    row = task.evaluate(answer, example)
    row["dialog"] = [_message("user", prompt), _message("assistant", answer)]
    row["raw"] = {"task_id": example["task_id"], "sample": example["sample"]}
    return row


# ===========================================================================
# 2. Result files
# ===========================================================================

class MissingRowsError(Exception):
    """Some requests got no answer, so their result rows are missing; the partial file is kept."""


def reload_partial(partial_path: Path) -> Tuple[Set[Tuple[str, int]], List[Dict[str, Any]]]:
    """
    The rows of an interrupted run, with their (task_id, sample) pairs.

    If a pair appears twice, the partial file is deleted and nothing is reloaded.
    """
    if not partial_path.exists():
        return set(), []
    rows = read_jsonl(partial_path)
    ids = set()
    for row in rows:
        oid = (row["raw"]["task_id"], row["raw"].get("sample", 0))
        if oid in ids:
            print(f"WARNING: example id {oid} appears twice in {partial_path}; the partial results are discarded")
            partial_path.unlink()
            return set(), []
        ids.add(oid)
    return ids, rows


def merge_partial(partial_path: Path, final_path: Path) -> None:
    """Write the rows of the partial file to the final results file, then delete the partial folder."""
    tmp_path = final_path.with_name(final_path.stem + "_tmp.jsonl")
    with open(tmp_path, "w") as f:
        for row in read_jsonl(partial_path):
            f.write(json.dumps(row) + "\n")
    tmp_path.rename(final_path)
    shutil.rmtree(partial_path.parent)
    print(f"Results saved to {final_path}")


# ===========================================================================
# 3. Running a task
# ===========================================================================

def _duration(seconds: float) -> str:
    """A duration as e.g. "45s", "12m03s" or "2h05m"."""
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"


def progress_line(task_name: str, n_done: int, n_total: int, n_failed: int, n_sent: int, n_finished: int, elapsed: float) -> str:
    """
    The progress of a run, e.g. "code_complexity_prediction/time_at_1: 111/640 answers (17%),
    0 without answer, 12m03s elapsed, ~57m25s left".

    Args:
        task_name: the run's task name.
        n_done: examples with a result row, those of an interrupted run included.
        n_total: examples selected by the task.
        n_failed: requests of this run that got no answer.
        n_sent: requests sent by this run.
        n_finished: requests of this run that finished (with or without an answer).
        elapsed: seconds since this run started sending.
    """
    line = f"{task_name}: {n_done}/{n_total} answers ({100 * n_done // max(n_total, 1)}%), {n_failed} without answer, {_duration(elapsed)} elapsed"
    if 0 < n_finished < n_sent:
        line += f", ~{_duration(elapsed / n_finished * (n_sent - n_finished))} left"
    return line


def compute_metrics(task: ComplexityPredictionTask, rows: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    Each of the task's metrics (task.metrics), averaged over the result rows,
    after combining the samples of each example into pass@k (task.aggregate_metrics).
    A metric with no values is -1, with a warning.
    """
    values: Dict[str, List[Any]] = defaultdict(list)
    for row in rows:
        values["raw"].append(row["raw"])
        for key, value in row.items():
            if key not in ("raw", "dialog"):
                values[key].append(value)
    values = task.aggregate_metrics(values)

    metrics = {}
    for name in task.metrics:
        if values[name]:
            metrics[name] = float(np.mean(values[name]))
        else:
            print(f"WARNING: metric {name} has no values")
            metrics[name] = -1
    return metrics


def run_task(task: ComplexityPredictionTask, client: Any, dump_dir: str, concurrency: int) -> Dict[str, float]:
    """
    Run a task on a model, write its result rows, and return its averaged metrics.

    Args:
        task: the task (code or problem complexity prediction).
        client: the model client, with call_chat(messages) returning the answer,
            or None if every attempt failed (see src/models/).
        dump_dir: the run folder.
        concurrency: number of requests sent in parallel.

    Returns:
        The task's metrics (e.g. {"pass_at_1": ...}), averaged over all result rows.

    Raises:
        MissingRowsError: if some requests got no answer; their rows are missing, the
            partial file is kept, and the final results file is not written.
        AssertionError: if two test-set rows have the same task_id.
    """
    dataset_name = f"{task.task_name}-{Path(task.test_set).stem}"
    final_path = Path(dump_dir) / "eval_results" / f"{dataset_name}.jsonl"
    partial_path = Path(dump_dir) / "eval_results" / dataset_name / "0.jsonl"

    if final_path.exists():
        print(f"{task.task_name} already run: the scores are computed from {final_path}")
        return compute_metrics(task, read_jsonl(final_path))

    examples = [dict(example, task_id=task_id(example)) for example in read_jsonl(Path(task.test_set))]
    ids = [example["task_id"] for example in examples]
    assert len(ids) == len(set(ids)), "two rows of the test set have the same task_id"

    done, rows = reload_partial(partial_path)
    if rows:
        print(f"Found results for {len(rows)} examples")
    selected = task.select(examples)
    todo = [ex for ex in selected if (ex["task_id"], ex["sample"]) not in done]
    print(f"{task.task_name}: {len(todo)} requests to send")

    partial_path.parent.mkdir(parents=True, exist_ok=True)
    n_failed = 0
    n_done = len(selected) - len(todo)
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {}
        for example in todo:
            prompt = task.build_prompt(example)
            futures[pool.submit(client.call_chat, [{"role": "user", "content": prompt}])] = (example, prompt)
        try:
            for future in as_completed(futures):
                example, prompt = futures[future]
                answer: Optional[str] = future.result()
                if answer is None:
                    # Every attempt failed: no result row, so that a rerun sends it again
                    n_failed += 1
                else:
                    # Scored and saved here, in the main thread, as each answer arrives
                    row = result_row(task, example, prompt, answer)
                    with open(partial_path, "a") as f:
                        f.write(json.dumps(row) + "\n")
                    n_done += 1
                n_finished = n_done - (len(selected) - len(todo)) + n_failed
                print(progress_line(task.task_name, n_done, len(selected), n_failed, len(todo), n_finished, time.monotonic() - start), flush=True)
        except BaseException:
            # A non-transient API error or an interruption: send nothing more
            for future in futures:
                future.cancel()
            raise

    if n_failed > 0:
        raise MissingRowsError(
            f"{n_failed} request(s) got no answer after every attempt, so their result rows are missing. "
            f"The other rows are kept in {partial_path.parent}/; "
            "run the same command again to send only the missing requests."
        )
    if not partial_path.exists():  # nothing was to be sent (an empty selection)
        partial_path.write_text("")
    merge_partial(partial_path, final_path)
    return compute_metrics(task, read_jsonl(final_path))
