"""
Summarize the finished runs of one experiment into one table: one row per model and
setting, with the pass@1 of both tasks, for time and space.

An experiment is a folder data/results/<round>/<date>_<experiment>/ written by the run scripts,
where <round> is the cleaning round of the test sets (round_1,
round_2 or round_3); each run is a folder inside it:
    code_complexity_prediction/<model>/<time|space>_cleaned_<setting>/
    problem_complexity_prediction/<model>/<time|space>_best_<setting>/
The two subtasks (time, space) and the two tasks of a model are grouped by
their common <setting>, e.g. "promptv6_at1_temp1_thinkadaptive_effortlow".

Columns, in percent:
    code time / code space        pass@1 of code complexity prediction
                                  (postprocessed_results.json: averaged per problem)
    problem time / problem space  pass@1 of problem complexity prediction (temp_results.json)
    parse error / unsupported     answers that are not in the grammar / in the grammar
                                  but outside the fragment F, over all four subtasks
                                  (the raw answers classified again with the current scorer)
A missing run is shown as "-".

The module has three parts:

1. Reading runs     resolve_run_dir(), find_runs(): the experiment folder and its runs, with their scores.
2. The table        summarize(): rows grouped by model and setting, as Markdown or CSV.
3. Command line     main().

Usage (from the project root):
    python src/tasks/metrics/summarize_results.py llm4code-v6                 # full runs of the newest round_2/<date>_llm4code-v6
    python src/tasks/metrics/summarize_results.py llm4code-v6 --round round_3 # the same experiment on the round-3 subsets
    python src/tasks/metrics/summarize_results.py smoke --tiny                # TINY=1 smoke tests only
    python src/tasks/metrics/summarize_results.py data/results/round_2/<folder> --csv data/results/round_2/<folder>/summary.csv
"""

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # the project root

from src.complexity.complexity_classes import PARSE_ERROR_ID, UNSUPPORTED_ID, classify  # noqa: E402


# ===========================================================================
# 1. Reading runs
# ===========================================================================

# The folder holding every experiment folder
RESULTS_DIR = Path(__file__).resolve().parents[3] / "data" / "results"

# Task folder -> (column prefix, test-set tag in the run folder name)
TASKS = {
    "code_complexity_prediction": ("code", "cleaned"),
    "problem_complexity_prediction": ("problem", "best"),
}

COLUMNS = ["code time", "code space", "problem time", "problem space"]


@dataclass
class Run:
    """
    One run folder: one task, one subtask (time or space), one model and setting.

    Attributes:
        model: the model folder name ("/" replaced by "__").
        setting: the folder name without the subtask and test-set tag.
        column: "code time", "code space", "problem time" or "problem space".
        pass_at_1: pass@1 in percent; None if the run has no scores yet.
        n_rows: number of result rows (answers).
        n_parse_errors, n_unsupported: result rows whose answer is a parse error, or unsupported.
    """

    model: str
    setting: str
    column: str
    pass_at_1: Optional[float]
    n_rows: int = 0
    n_parse_errors: int = 0
    n_unsupported: int = 0


def resolve_run_dir(name: str, round_name: str) -> Path:
    """
    The experiment folder given on the command line: a path, the folder's name under
    data/results/<round_name>/ (e.g. "2026-10-08_llm4code-v6"), or the experiment's
    name as given to the run scripts (e.g. "llm4code-v6"), which selects the newest
    data/results/<round_name>/<date>_<name>/ like the run scripts do.

    Args:
        name: the folder or experiment name, or a path.
        round_name: the cleaning round of the test sets, "round_1", "round_2" or "round_3" (ignored for a path).

    Raises:
        SystemExit: if no such folder exists; the message lists the existing ones.
    """
    round_dir = RESULTS_DIR / round_name
    for candidate in (Path(name), round_dir / name):
        if candidate.is_dir():
            return candidate
    dated = sorted(round_dir.glob(f"[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]_{name}"))
    if dated:
        return dated[-1]
    existing = sorted(p.name for p in round_dir.iterdir() if p.is_dir()) if round_dir.is_dir() else []
    raise SystemExit(f"No experiment folder {name!r}. Existing ones in {round_dir}: {', '.join(existing) or 'none'}")


def _read_json(path: Path) -> Optional[dict]:
    """The content of a JSON file, or None if it does not exist."""
    return json.loads(path.read_text()) if path.is_file() else None


def _answer(row: dict) -> str:
    """The answer of a result row as the task scored it: the raw answer without its <think> block."""
    answer = row.get("answer")
    if answer is None:  # rows written before the raw answer was stored: the last assistant message
        answer = next((m.get("body") or "" for m in reversed(row.get("dialog") or []) if m.get("source") == "assistant"), "")
    return re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL).strip()


def _count_failures(run_dir: Path) -> Tuple[int, int, int]:
    """
    Count the result rows of a run, and those whose answer is a parse error or unsupported.

    Returns:
        (rows, parse errors, unsupported), read from the final results files in eval_results/.
    """
    n_rows = n_parse_errors = n_unsupported = 0
    for path in run_dir.glob("eval_results/*/*.jsonl"):
        for line in path.read_text().splitlines():
            if line.strip():
                n_rows += 1
                class_id = classify(_answer(json.loads(line))).class_id
                n_parse_errors += class_id == PARSE_ERROR_ID
                n_unsupported += class_id == UNSUPPORTED_ID
    return n_rows, n_parse_errors, n_unsupported


def _pass_at_1(task: str, run_dir: Path, time_or_space: str) -> Optional[float]:
    """
    The pass@1 of a run, in percent.

    Code complexity prediction: from postprocessed_results.json (averaged per
    problem). Problem complexity prediction: from temp_results.json (one row
    per problem).
    """
    if task == "code_complexity_prediction":
        scores = _read_json(run_dir / "postprocessed_results.json") or {}
        return scores.get(f"task/code_complexity_prediction/{time_or_space}/pass_at_1")
    scores = _read_json(run_dir / "temp_results.json") or {}
    values = [v for k, v in scores.items() if k.endswith("/pass_at_1")]
    return values[0] if values else None


def find_runs(results_dir: Path, tiny: bool = False) -> List[Run]:
    """
    Every run folder of an experiment, with its scores.

    Args:
        results_dir: the experiment folder, data/results/<round>/<date>_<experiment>/.
        tiny: if True, only the TINY=1 smoke tests; otherwise only full runs.

    Returns:
        The runs, in no particular order.
    """
    runs = []
    for task, (prefix, test_set_tag) in TASKS.items():
        pattern = re.compile(rf"^(time|space)_{test_set_tag}_(.+)$")
        for run_dir in sorted(results_dir.glob(f"{task}/*/*")):
            match = pattern.match(run_dir.name)
            if not run_dir.is_dir() or not match:
                continue
            time_or_space, setting = match.groups()
            if ("_tiny_" in f"_{setting}_") != tiny:
                continue
            n_rows, n_parse_errors, n_unsupported = _count_failures(run_dir)
            runs.append(Run(
                model=run_dir.parent.name,
                setting=setting,
                column=f"{prefix} {time_or_space}",
                pass_at_1=_pass_at_1(task, run_dir, time_or_space),
                n_rows=n_rows,
                n_parse_errors=n_parse_errors,
                n_unsupported=n_unsupported,
            ))
    return runs


# ===========================================================================
# 2. The table
# ===========================================================================

@dataclass
class Row:
    """
    One line of the table: a model and setting, with the runs of its subtasks.

    Attributes:
        model: the model folder name.
        setting: the shared setting of its runs.
        scores: pass@1 per column.
        n_rows, n_parse_errors, n_unsupported: answers, parse errors and unsupported answers over all its runs.
    """

    model: str
    setting: str
    scores: Dict[str, Optional[float]] = field(default_factory=dict)
    n_rows: int = 0
    n_parse_errors: int = 0
    n_unsupported: int = 0

    def cells(self) -> List[str]:
        """The table cells: model, setting, the four pass@1 columns, parse errors and unsupported (in %)."""
        def fmt(value):
            return "-" if value is None else f"{value:.1f}"
        def share(n):
            return 100.0 * n / self.n_rows if self.n_rows else None
        return ([self.model, self.setting] + [fmt(self.scores.get(c)) for c in COLUMNS]
                + [fmt(share(self.n_parse_errors)), fmt(share(self.n_unsupported))])


def summarize(runs: List[Run]) -> List[Row]:
    """
    Group runs by model and setting.

    Returns:
        One Row per (model, setting), sorted by model then setting.
    """
    rows: Dict[Tuple[str, str], Row] = {}
    for run in runs:
        row = rows.setdefault((run.model, run.setting), Row(run.model, run.setting))
        row.scores[run.column] = run.pass_at_1
        row.n_rows += run.n_rows
        row.n_parse_errors += run.n_parse_errors
        row.n_unsupported += run.n_unsupported
    return [rows[key] for key in sorted(rows)]


HEADER = ["model", "setting"] + COLUMNS + ["parse error", "unsupported"]


def to_markdown(rows: List[Row]) -> str:
    """The rows as a Markdown table."""
    lines = ["| " + " | ".join(HEADER) + " |", "|" + "---|" * len(HEADER)]
    lines += ["| " + " | ".join(row.cells()) + " |" for row in rows]
    return "\n".join(lines)


def write_csv(rows: List[Row], path: Path) -> None:
    """Write the rows to a CSV file, with the same columns as the Markdown table."""
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        writer.writerows(row.cells() for row in rows)


# ===========================================================================
# 3. Command line
# ===========================================================================

def main() -> None:
    """Print the table of all runs (and optionally write it as CSV)."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dir", help="the experiment: its name, its folder name under data/results/<round>/, or a path")
    parser.add_argument("--round", default="round_2", choices=["round_1", "round_2", "round_3"], help="the cleaning round of the test sets (default: round_2)")
    parser.add_argument("--tiny", action="store_true", help="summarize the TINY=1 smoke tests instead of full runs")
    parser.add_argument("--csv", type=Path, help="also write the table to this CSV file")
    args = parser.parse_args()

    run_dir = resolve_run_dir(args.run_dir, args.round)
    rows = summarize(find_runs(run_dir, tiny=args.tiny))
    if not rows:
        print(f"No {'smoke-test' if args.tiny else 'full'} runs found in {run_dir}")
        return
    print("pass@1 (%) per task and subtask; parse error / unsupported = % of answers not in the grammar / "
          "in the grammar but outside the fragment F\n")
    print(to_markdown(rows))
    if args.csv:
        write_csv(rows, args.csv)
        print(f"\nSaved to {args.csv}")


if __name__ == "__main__":
    main()
