# Scoring of finished runs (`src/tasks/metrics`)

| Module | Content |
|---|---|
| [score_code_run.py](score_code_run.py) | per-problem scores of code complexity prediction: groups the result rows by solution and problem, and computes pass@k |
| [analyze_results.py](analyze_results.py) | figures and a summary of the finished runs of both tasks: pass@1 per model (time and space; one figure per task), answers split by outcome against the ground truth (equivalent / higher / lower / incomparable / unknown / parse error / unsupported; one figure per task), and the causes of parse errors and unsupported answers (one figure, both tasks); a model is shown once its time and space runs are finished (needs matplotlib) |
| [summarize_results.py](summarize_results.py) | one table of all runs: pass@1 of both tasks, time and space, per model and setting, and the shares of parse errors and unsupported answers (Markdown, optionally CSV) |
| [score_problem_run.py](score_problem_run.py) | the answers of a problem complexity prediction run against the best known complexity: pass@1 and the counts of equivalent, lower, higher, incomparable, unknown, parse error and unsupported answers (called by `run_problem_complexity_prediction.sh`) |

`run_code_complexity_prediction.sh` calls `score_code_run.py` after `eval.py`; it can also be run on its own (from
the project root):

```bash
python src/tasks/metrics/score_code_run.py \
    --results_file_path data/results/round_2/<date>_<experiment>/code_complexity_prediction/<model>/<folder>/eval_results/code_complexity_prediction/time_at_1-code_time_complexity_test_set.jsonl \
    --dump_dir data/results/round_2/<date>_<experiment>/code_complexity_prediction/<model>/<folder> \
    --test_set_file_path data/round_2/code_time_complexity_test_set.jsonl \
    --time_or_space time --at_k 1
```

It prints and writes to `postprocessed_results.json` in the dump folder `pass@k`: the average over problems of
the average pass@k of their solutions, so that problems with many solutions do not weigh more.

The analysis and the summary classify every stored raw answer again with the current
`src/complexity/complexity_classes.py`, so every stored run is judged by the same scorer.

`score_code_run.py` checks that every result row belongs to the test set, and warns if the run did not cover all of it (e.g.
with `TINY=1`). Problem complexity prediction needs no per-problem aggregation: one row per problem (per sample), and
the run script prints its pass@1 and the breakdown of `predicted_vs_best` with
[score_problem_run.py](score_problem_run.py).

The table and the figures cover one experiment, given by its name (the newest `data/results/<round>/<date>_<name>/`),
its folder name under `data/results/<round>/`, or a path; `--round` is the cleaning round of the test sets the
runs were scored on, `round_2` (default) or `round_3`:

```bash
python src/tasks/metrics/summarize_results.py llm4code-v6 [--tiny] [--csv <file>]
python src/tasks/metrics/analyze_results.py llm4code-v6 --round round_3
```


The figures (`scores_code.png`, `scores_problem.png`, `decomposition_code.png`, `decomposition_problem.png`,
`failure_causes.png`) and `summary.md` are written to `<experiment folder>/analysis/`.
