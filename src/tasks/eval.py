"""
Entry point of the ComplexityInspector(Bench) harness: runs one task (code or
problem complexity prediction, time or space) on one model and saves the results.

It builds the task and the model client, runs the task (runner.py), and writes
to the run folder (--dump_dir):
- eval_params.json: the options of the run, the git commit of the code, the
  prompt version and the date;
- eval_results/<task name>-<test set>.jsonl: one result row per answer (see runner.py);
- temp_results.json: the metrics averaged over all answers, keyed
  "task/<task name>/<metric>".

The per-problem score of code complexity prediction (pass@k) is computed
afterwards from the result rows by metrics/; the run scripts in the
project root do both steps.

The model clients are in src/models/: OpenAIGen (openai_models/client.py),
AnthropicGen (anthropic_models/client.py) and OpenRouterGen
(openrouter_models/client.py).

Usage (from the project root; the run scripts call it):
    python src/tasks/eval.py --task code_complexity_prediction --subtask time \\
        --test_set data/round_2/code_time_complexity_test_set.jsonl \\
        --model gpt-4o-mini --dump_dir data/results/<dir> [--tiny] [--at_k 1] ...

Options:
    --task         code_complexity_prediction or problem_complexity_prediction (required)
    --subtask      time or space (required)
    --test_set     the test set (.jsonl, required)
    --model        model name sent to the API (required)
    --dump_dir     the run folder (required)
    --at_k         the largest k of pass@k: 1 (default), 2, 5, 10 or 100; each example
                   is sent 2 * k times for k > 1
    --tiny         only the first 5 problems (a smoke test)
    --provider     openai (default), anthropic or openrouter
    --effort       low, medium, high, xhigh or max (anthropic only)
    --served_by    OpenRouter provider slug, e.g. deepinfra/fp8 (openrouter only, required)
    --thinking     on or off (openrouter only)
    --max_tokens   maximum generated tokens per answer, thinking included (default 16384)
    --concurrency  requests sent in parallel (default 16)

The module has two parts:

1. Settings     the command line, the task, the client, the run's parameters.
2. Entry point  main().
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../"))  # the project root

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from src.models.anthropic_models.client import EFFORT_LEVELS, AnthropicGen, AnthropicGenArgs
from src.models.openai_models.client import OpenAIGen, OpenAIGenArgs
from src.models.openrouter_models.client import THINKING_VALUES, OpenRouterGen, OpenRouterGenArgs
from src.tasks.base_task import PROMPT_VERSION, ComplexityPredictionTask
from src.tasks.code_complexity_prediction import CodeComplexityPredictionTask
from src.tasks.problem_complexity_prediction import ProblemComplexityPredictionTask
from src.tasks.runner import MissingRowsError, run_task
from src.tasks.utils import DEFAULT_PASS_ATS

TASKS = {
    "code_complexity_prediction": CodeComplexityPredictionTask,
    "problem_complexity_prediction": ProblemComplexityPredictionTask,
}


# ===========================================================================
# 1. Settings
# ===========================================================================

def parse_args() -> argparse.Namespace:
    """
    The command-line options (see the module docstring).

    Exits with an error if a setting is given with a provider it does not apply to
    (--effort without anthropic, --served_by or --thinking without openrouter), or
    if --served_by is missing with openrouter.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--task", required=True, choices=list(TASKS))
    parser.add_argument("--subtask", required=True, choices=["time", "space"])
    parser.add_argument("--test_set", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dump_dir", required=True)
    parser.add_argument("--at_k", type=int, default=1, choices=[int(k[3:]) for k in DEFAULT_PASS_ATS])
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--provider", default="openai", choices=["openai", "anthropic", "openrouter"])
    parser.add_argument("--effort", choices=EFFORT_LEVELS)
    parser.add_argument("--served_by")
    parser.add_argument("--thinking", choices=THINKING_VALUES)
    parser.add_argument("--max_tokens", type=int, default=16384)
    parser.add_argument("--concurrency", type=int, default=16)
    args = parser.parse_args()

    if args.effort is not None and args.provider != "anthropic":
        parser.error("--effort is only supported with --provider anthropic")
    if (args.served_by is not None or args.thinking is not None) and args.provider != "openrouter":
        parser.error("--served_by and --thinking are only supported with --provider openrouter")
    if args.provider == "openrouter" and not args.served_by:
        parser.error("--served_by is required with --provider openrouter")
    return args


def make_client(args: argparse.Namespace) -> Any:
    """The model client of --provider, with the run's settings."""
    if args.provider == "openai":
        return OpenAIGen(OpenAIGenArgs(model=args.model, max_tokens=args.max_tokens))
    if args.provider == "anthropic":
        return AnthropicGen(AnthropicGenArgs(model=args.model, max_tokens=args.max_tokens, effort=args.effort))
    return OpenRouterGen(OpenRouterGenArgs(model=args.model, max_tokens=args.max_tokens, served_by=args.served_by, thinking=args.thinking))


def git_commit() -> str:
    """The commit of the code, with "-dirty" if tracked files have uncommitted changes; "unknown" outside git."""
    def git(*command: str) -> str:
        return subprocess.run(["git", *command], capture_output=True, text=True, check=True).stdout.strip()

    try:
        commit = git("rev-parse", "HEAD")
        return commit + ("-dirty" if git("status", "--porcelain", "--untracked-files=no") else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_params(args: argparse.Namespace) -> Dict[str, Any]:
    """The parameters saved in eval_params.json: the options, the commit, the prompt version and the date."""
    return dict(
        vars(args),
        git_commit=git_commit(),
        prompt_version=PROMPT_VERSION,
        date=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


# ===========================================================================
# 2. Entry point
# ===========================================================================

def main() -> None:
    """
    Run the task and save the parameters, the result rows and the metrics.

    Exits with status 1 if some requests got no answer (their result rows are
    missing; running the same command again sends only those).
    """
    args = parse_args()
    task: ComplexityPredictionTask = TASKS[args.task](args.test_set, args.subtask, at_k=args.at_k, tiny=args.tiny)
    client = make_client(args)

    os.makedirs(args.dump_dir, exist_ok=True)
    with open(Path(args.dump_dir) / "eval_params.json", "w") as f:
        json.dump(run_params(args), f, sort_keys=True, indent=4)

    try:
        metrics = run_task(task, client, args.dump_dir, args.concurrency)
    except MissingRowsError as e:
        sys.exit(f"Error: {e}")
    finally:
        if isinstance(client, OpenRouterGen):
            client.print_summary()

    scores = {f"task/{task.task_name}/{name}": value for name, value in metrics.items()}
    res_path = Path(args.dump_dir) / "temp_results.json"
    with open(res_path, "w") as f:
        json.dump(scores, f, sort_keys=True, indent=4)
    print(f"Results on {task.task_name}: " + " - ".join(f"{name}: {value:.2f}" for name, value in metrics.items()))


if __name__ == "__main__":
    main()
