"""
Analyze the finished runs of an experiment, for both tasks, and draw figures.

For every full run in an experiment folder (smoke tests excluded),
data/results/<round>/<date>_<experiment>/<task>/<model>/<folder>/, each answer gets one
of seven outcomes against its ground truth (the solution's label in code complexity
prediction, the best known complexity in problem complexity prediction):
    equivalent    the same normal form: correct (pass_at_1 = 100)
    higher        legal, and proven to grow strictly faster: an overestimate
    lower         legal, and proven to grow strictly slower: an underestimate (in
                  problem complexity prediction, a claim to beat the best known)
    incomparable  legal, and proven that neither is O() of the other (e.g. other variables)
    unknown       legal and wrong, with no relation proven
    parse error   not an expression of the grammar
    unsupported   in the grammar, but outside the fragment F (or log(1), or a
                  value beyond the limits)
The raw answer is classified again with the current module, so runs stored by
earlier versions are judged like new ones. Every parse error and unsupported
answer gets a cause (see PARSE_ERROR_CAUSES and UNSUPPORTED_CAUSES; every answer outside
the fragment F has the one cause "not in F"). A model and
setting is shown only when both its time and space runs are finished.

Outputs, in <experiment folder>/analysis/ by default:
    scores_code.png, scores_problem.png
                         pass@1 per model, time and space: per-problem averages for
                         code complexity prediction (postprocessed_results.json),
                         per-answer for problem complexity prediction (temp_results.json)
    decomposition_code.png, decomposition_problem.png
                         share of each outcome per model, time and space
    failure_causes.png   parse errors and unsupported answers per cause, per model,
                         both tasks (time and space together)
    summary.md           the numbers behind the figures

The module has four parts:

1. Reading runs   load_runs(): the rows and scores of the full runs of one task in an experiment
                  (its folder found by resolve_run_dir() of summarize_results.py).
2. Outcomes       answer_outcome(), failure_cause().
3. Figures        one function per figure, and the summary.
4. Command line   main().

Usage (from the project root; needs matplotlib):
    python src/tasks/metrics/analyze_results.py <experiment name, folder name or path> [--round round_1|round_2|round_3] [--out_dir <folder>]
    e.g. python src/tasks/metrics/analyze_results.py llm4code-v6               # data/results/round_2/<date>_llm4code-v6
         python src/tasks/metrics/analyze_results.py llm4code-v6 --round round_3
"""

import argparse
import collections
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.complexity.complexity_classes import PARSE_ERROR_ID, UNSUPPORTED_ID, classify, compare  # noqa: E402
from src.tasks.metrics.summarize_results import resolve_run_dir  # noqa: E402


# ===========================================================================
# 1. Reading runs
# ===========================================================================

SUBTASKS = ("time", "space")

# Per task: the test-set tag of its run folders, its short name in file names, and its title
TASKS = {
    "code_complexity_prediction": ("cleaned", "code", "Code complexity prediction"),
    "problem_complexity_prediction": ("best", "problem", "Problem complexity prediction"),
}


@dataclass
class Run:
    """
    The full runs of one model and setting on one task, time and space.

    Attributes:
        label: the name shown in figures, e.g. "claude-sonnet-5 (effort low)".
        setting: the folder name without the subtask and test-set tag.
        rows: result rows per subtask, each with its outcome added (answer_outcome).
        scores: pass@1 per subtask (see the module docstring).
    """

    label: str
    setting: str
    rows: Dict[str, List[dict]] = field(default_factory=dict)
    scores: Dict[str, Optional[float]] = field(default_factory=dict)


def _label(model: str, setting: str) -> str:
    """
    The figure label of a model and setting: the model, plus its effort
    (Anthropic) or its thinking setting (OpenRouter) if any.
    """
    effort = re.search(r"_effort([a-z]+)", setting)
    if effort:
        return f"{model} (effort {effort.group(1)})"
    thinking = re.search(r"_think(on|off)(?:_|$)", setting)
    return f"{model} (thinking {thinking.group(1)})" if thinking else model


def _pass_at_1(task: str, run_dir: Path, subtask: str) -> Optional[float]:
    """pass@1 of a finished run: per problem for code, per answer for problem complexity prediction."""
    if task == "code_complexity_prediction":
        path, key = run_dir / "postprocessed_results.json", f"task/code_complexity_prediction/{subtask}/pass_at_1"
        scores = json.loads(path.read_text()) if path.is_file() else {}
        return scores.get(key)
    path = run_dir / "temp_results.json"
    scores = json.loads(path.read_text()) if path.is_file() else {}
    return next((value for key, value in scores.items() if key.endswith("/pass_at_1")), None)


def load_runs(experiment_dir: Path, task: str) -> List[Run]:
    """
    Every full run of a task (TINY=1 smoke tests excluded) with its rows, their outcomes, and its scores.

    Args:
        experiment_dir: the experiment folder.
        task: "code_complexity_prediction" or "problem_complexity_prediction".

    Returns:
        One Run per model and setting whose time and space runs are both finished,
        sorted by label. The unfinished ones are listed on the terminal.
    """
    tag = TASKS[task][0]
    runs: Dict[tuple, Run] = {}
    for run_dir in sorted((experiment_dir / task).glob("*/*")):
        match = re.match(rf"^(time|space)_{tag}_(.+)$", run_dir.name)
        if not run_dir.is_dir() or not match or "_tiny_" in f"_{match.group(2)}_":
            continue
        subtask, setting = match.groups()
        model = run_dir.parent.name
        run = runs.setdefault((model, setting), Run(_label(model, setting), setting))
        results = list(run_dir.glob(f"eval_results/{task}/*.jsonl"))  # the final results file, once the run is finished
        if not results:
            continue
        rows = [json.loads(line) for line in results[0].read_text().splitlines() if line.strip()]
        for row in rows:
            row["outcome"], row["error"] = answer_outcome(row)
        run.rows[subtask] = rows
        run.scores[subtask] = _pass_at_1(task, run_dir, subtask)
    finished = [run for run in runs.values() if all(subtask in run.rows for subtask in SUBTASKS)]
    for run in runs.values():
        if run not in finished:
            print(f"{task}: {run.label} skipped (unfinished: {', '.join(s for s in SUBTASKS if s not in run.rows)})")
    return sorted(finished, key=lambda run: run.label)


# ===========================================================================
# 2. Outcomes
# ===========================================================================

OUTCOMES = ["equivalent", "higher", "lower", "incomparable", "unknown", "parse error", "unsupported"]
OUTCOME_COLORS = {
    "equivalent": "#2e7d32",
    "higher": "#ef6c00",
    "lower": "#ffb74d",
    "incomparable": "#90a4ae",
    "unknown": "#d7ccc8",
    "parse error": "#c62828",
    "unsupported": "#6a1b9a",
}
# The legend of each outcome, per task (what "higher" and "lower" are compared with)
OUTCOME_LABELS = {
    "code_complexity_prediction": {
        "equivalent": "correct", "higher": "higher (overestimate)", "lower": "lower (underestimate)",
        "incomparable": "incomparable (e.g. other variables)", "unknown": "unknown",
        "parse error": "parse error", "unsupported": "unsupported",
    },
    "problem_complexity_prediction": {
        "equivalent": "correct (= best known)", "higher": "higher than best known", "lower": "lower than best known",
        "incomparable": "incomparable (e.g. other variables)", "unknown": "unknown",
        "parse error": "parse error", "unsupported": "unsupported",
    },
}

PARSE_ERROR_CAUSES = [
    "uppercase or undeclared variable",
    "division",
    "subtraction",
    "function outside the grammar",
    "not a single expression",
]
UNSUPPORTED_CAUSES = [
    "not in F",  # in the grammar, but outside the fragment F (whichever rule of F it breaks)
    "log(1)",
    "a value beyond the limits",
]
FAILURE_CAUSES = PARSE_ERROR_CAUSES + UNSUPPORTED_CAUSES
# Parse-error causes in reds and browns, unsupported causes in purples
CAUSE_COLORS = ["#b71c1c", "#e53935", "#ef9a9a", "#8d6e63", "#9e9e9e",
                "#6a1b9a", "#ab47bc", "#e1bee7"]


def raw_answer(row: dict) -> str:
    """The answer of a result row as the task scored it: the raw answer without its <think> block."""
    answer = row.get("answer")
    if answer is None:  # rows written before the raw answer was stored: the last assistant message
        answer = next((m.get("body") or "" for m in reversed(row.get("dialog") or []) if m.get("source") == "assistant"), "")
    return re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL).strip()


def answer_outcome(row: dict) -> tuple:
    """
    The outcome of one answer (see the module docstring), with the current module.

    Args:
        row: a result row, with the answer (or the dialog, in a row without
            one) and true_complexity.

    Returns:
        (outcome, error): one of OUTCOMES; why the answer is a parse error or
        unsupported, else None.
    """
    predicted = classify(raw_answer(row))
    truth = classify(row["true_complexity"]["expression"])
    if predicted.class_id == PARSE_ERROR_ID:
        return "parse error", predicted.error
    if predicted.class_id == UNSUPPORTED_ID:
        return "unsupported", predicted.error
    return compare(predicted, truth), None


def failure_cause(outcome: str, error: str) -> str:
    """
    The cause of a parse error or an unsupported answer, from its error message.

    Returns:
        One of PARSE_ERROR_CAUSES or UNSUPPORTED_CAUSES.
    """
    if outcome == "unsupported":
        if error.startswith("outside the fragment F"):
            return "not in F"
        return "log(1)" if error.startswith("log(") else "a value beyond the limits"
    if "found '/'" in error:
        return "division"
    if "character '-'" in error:
        return "subtraction"
    if re.search(r"character '[√!]'", error):
        return "function outside the grammar"
    word = re.search(r"unknown word '(\w+)'", error)
    if word:
        token = word.group(1)
        if token.lower() in {"min", "max", "sum", "sqrt", "abs", "ceil", "floor", "exp"}:
            return "function outside the grammar"
        if len(token) <= 2 and token.isupper() and re.search(rf"O\([^)]*\b{token}\b", error):
            return "uppercase or undeclared variable"
    return "not a single expression"


def decompose(rows: List[dict]) -> Dict[str, int]:
    """Number of answers per outcome."""
    counts = collections.Counter(row["outcome"] for row in rows)
    return {outcome: counts[outcome] for outcome in OUTCOMES}


def failure_causes(run: Run) -> collections.Counter:
    """Number of parse errors and unsupported answers per cause, time and space together."""
    return collections.Counter(failure_cause(row["outcome"], row["error"])
                               for rows in run.rows.values() for row in rows if row["error"])


# ===========================================================================
# 3. Figures
# ===========================================================================

def _ticks(runs: List[Run]) -> List[str]:
    """Model labels on two lines, for the x axis."""
    return [run.label.replace(" (", "\n(") for run in runs]


def plot_scores(runs: List[Run], task: str, path: Path) -> None:
    """Bars of pass@1 per model, one panel per subtask."""
    fig, axes = plt.subplots(1, 2, figsize=(max(6, 1.3 * len(runs)) * 2, 4.8), sharey=True)
    x = np.arange(len(runs))
    for ax, subtask in zip(axes, SUBTASKS):
        bars = ax.bar(x, [run.scores.get(subtask) or 0 for run in runs], 0.6, color="#1565c0", edgecolor="white")
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=1)
        ax.set_title(f"{subtask} complexity")
        ax.set_xticks(x, _ticks(runs), fontsize=8)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
    per = "averaged over problems" if task == "code_complexity_prediction" else "over problems"
    axes[0].set_ylabel(f"pass@1 (%), {per}")
    fig.suptitle(f"{TASKS[task][2]}: pass@1 per model")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_decomposition(runs: List[Run], task: str, path: Path) -> None:
    """100% stacked horizontal bars of the answer outcomes, one panel per subtask."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.75 * len(runs) + 2.2), sharey=True)
    y = np.arange(len(runs))[::-1]
    for ax, subtask in zip(axes, SUBTASKS):
        left = np.zeros(len(runs))
        for outcome in OUTCOMES:
            shares = np.array([100.0 * decompose(run.rows[subtask])[outcome] / max(len(run.rows[subtask]), 1) for run in runs])
            bars = ax.barh(y, shares, left=left, color=OUTCOME_COLORS[outcome], label=OUTCOME_LABELS[task][outcome],
                           edgecolor="white")
            for bar, share in zip(bars, shares):
                if share >= 4:
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_y() + bar.get_height() / 2, f"{share:.0f}",
                            ha="center", va="center", fontsize=8,
                            color="white" if outcome in ("equivalent", "higher", "parse error", "unsupported") else "black")
            left += shares
        failed = [100.0 * sum(decompose(run.rows[subtask])[o] for o in ("parse error", "unsupported"))
                  / max(len(run.rows[subtask]), 1) for run in runs]
        for yi, share in zip(y, failed):
            ax.text(101, yi, f"{share:.1f}", va="center", fontsize=8, color=OUTCOME_COLORS["parse error"])
        ax.set_title(f"{subtask} complexity (parse error + unsupported % at the right)")
        ax.set_xlim(0, 108)
        ax.set_xlabel("share of answers (%)")
        ax.set_yticks(y, [run.label for run in runs], fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(OUTCOMES), fontsize=8, frameon=False)
    truth = "the label" if task == "code_complexity_prediction" else "the best known complexity"
    fig.suptitle(f"{TASKS[task][2]}: outcomes of the answers against {truth}")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_failure_causes(runs_by_task: Dict[str, List[Run]], path: Path) -> None:
    """Stacked bars of the parse errors and unsupported answers per cause, one panel per task, time and space together."""
    tasks = [task for task in TASKS if runs_by_task.get(task)]
    seen = {cause for task in tasks for run in runs_by_task[task] for cause in failure_causes(run)}
    legend = [("parse error: " if cause in PARSE_ERROR_CAUSES else "unsupported: ") + cause
              for cause in FAILURE_CAUSES if cause in seen]
    widths = [max(len(runs_by_task[task]), 2) for task in tasks]
    panels = max(sum(widths) * 1.4, 6)  # inches for the panels
    room = 0.6 + 0.075 * max((len(label) for label in legend), default=0)  # inches for the legend at the right
    fig, axes = plt.subplots(1, len(tasks), figsize=(panels + room, 5.2),
                             gridspec_kw={"width_ratios": widths}, squeeze=False)
    top = 1
    for ax, task in zip(axes[0], tasks):
        runs = runs_by_task[task]
        x = np.arange(len(runs))
        bottom = np.zeros(len(runs))
        causes = [failure_causes(run) for run in runs]
        for cause, color in zip(FAILURE_CAUSES, CAUSE_COLORS):
            counts = np.array([c[cause] for c in causes])
            ax.bar(x, counts, bottom=bottom, color=color, label=cause, edgecolor="white")
            bottom += counts
        for xi, total, run in zip(x, bottom, runs):
            n = sum(len(rows) for rows in run.rows.values())
            ax.text(xi, total, f"{int(total)}\n({100 * total / n:.1f}%)", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x, _ticks(runs), fontsize=8)
        ax.set_title(TASKS[task][2])
        top = max(top, bottom.max())
    for ax in axes[0]:
        ax.set_ylim(0, top * 1.25)
    axes[0][0].set_ylabel("parse errors and unsupported answers (time + space)")
    # one legend at the right, only the causes that occur, parse errors first
    handles, labels = axes[0][0].get_legend_handles_labels()
    if legend:
        fig.legend([h for h, label in zip(handles, labels) if label in seen], legend,
                   loc="center left", bbox_to_anchor=(panels / (panels + room), 0.5), fontsize=8, frameon=False)
    fig.suptitle("Why answers were parse errors or unsupported")
    fig.tight_layout(rect=(0, 0, panels / (panels + room), 1))
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def write_summary(runs_by_task: Dict[str, List[Run]], path: Path) -> None:
    """The numbers behind the figures, as Markdown tables."""
    lines = ["# Analysis of the finished runs", ""]
    for task, runs in runs_by_task.items():
        if not runs:
            continue
        title = TASKS[task][2]
        per = "per-problem averages" if task == "code_complexity_prediction" else "over problems"
        lines += [f"## {title}", "", f"### pass@1 ({per}, %)", "",
                  "| model | time | space |", "|---|---|---|"]
        for run in runs:
            lines.append(f"| {run.label} | " + " | ".join(f"{run.scores.get(s) or 0:.1f}" for s in SUBTASKS) + " |")
        for subtask in SUBTASKS:
            lines += ["", f"### Outcomes, {subtask} (% of answers)", "",
                      "| model | answers | " + " | ".join(OUTCOME_LABELS[task][o] for o in OUTCOMES) + " |",
                      "|---|---|" + "---|" * len(OUTCOMES)]
            for run in runs:
                rows = run.rows[subtask]
                counts = decompose(rows)
                lines.append(f"| {run.label} | {len(rows)} | " +
                             " | ".join(f"{100 * counts[o] / max(len(rows), 1):.1f}" for o in OUTCOMES) + " |")
        for name, causes in (("Parse errors", PARSE_ERROR_CAUSES), ("Unsupported answers", UNSUPPORTED_CAUSES)):
            lines += ["", f"### {name} by cause (time + space)", "",
                      "| model | " + " | ".join(causes) + " |", "|---|" + "---|" * len(causes)]
            for run in runs:
                counts = failure_causes(run)
                lines.append(f"| {run.label} | " + " | ".join(str(counts[c]) for c in causes) + " |")
        lines.append("")
    path.write_text("\n".join(lines))


# ===========================================================================
# 4. Command line
# ===========================================================================

def main() -> None:
    """Draw every figure and write the summary for the finished runs of both tasks."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dir", help="the experiment: its name, its folder name under data/results/<round>/, or a path")
    parser.add_argument("--round", default="round_2", choices=["round_1", "round_2", "round_3"], help="the cleaning round of the test sets (default: round_2)")
    parser.add_argument("--out_dir", type=Path, help="default: <experiment folder>/analysis")
    args = parser.parse_args()

    experiment_dir = resolve_run_dir(args.run_dir, args.round)
    out_dir = args.out_dir or experiment_dir / "analysis"
    runs_by_task = {task: load_runs(experiment_dir, task) for task in TASKS}
    if not any(runs_by_task.values()):
        print(f"No finished runs found in {experiment_dir}")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    for task, runs in runs_by_task.items():
        if runs:
            short = TASKS[task][1]
            plot_scores(runs, task, out_dir / f"scores_{short}.png")
            plot_decomposition(runs, task, out_dir / f"decomposition_{short}.png")
    plot_failure_causes(runs_by_task, out_dir / "failure_causes.png")
    write_summary(runs_by_task, out_dir / "summary.md")
    counts = ", ".join(f"{len(runs)} {TASKS[task][1]}" for task, runs in runs_by_task.items())
    print(f"Wrote the analysis of the finished runs ({counts}) to {out_dir}")


if __name__ == "__main__":
    main()
