# ComplexityInspector(Bench) 🔍

**Version 1.0**, the version evaluated in the accompanying paper. ComplexityInspector is under active
development; later versions will be released separately, and this version stays available unchanged.

ComplexityInspector(Bench) is a benchmark of whether language models can determine the time and space
complexity of code and of problems. It has two tasks:

| Task | The model sees | It answers | Ground truth | Size |
|---|---|---|---|---|
| **Code complexity prediction** (`code_complexity_prediction`) | a problem description and one human solution in Python | the time or space complexity of that solution | the solution's label | 640 solutions (time), 636 (space) |
| **Problem complexity prediction** (`problem_complexity_prediction`) | a problem description only | the best time or space complexity a solution can achieve | the best label among the problem's solutions | 278 problems (time), 278 (space) |

The model answers with one big-O expression in a formal grammar, using the variables that the problem
description defines (e.g. `O(n*log(n)+m)`). The answer is parsed, rewritten into a normal form by explicit
rules, and compared exactly with the ground truth. Variables are never renamed, so `O(n)` and `O(m)` are
different answers.

The benchmark is derived from [BigO(Bench)](https://github.com/facebookresearch/BigOBench) (Chambon et al.,
2025): its problems, solutions and complexity labels come from the BigO(Bench) test sets, which were cleaned so
that every problem states its variables, and whose labels were then checked (three cleaning rounds; see
[data/README.md](data/README.md)). The complexity generation task of BigO(Bench) is not included; it will
be redone with formal methods in future versions of ComplexityInspector.

## Getting the data 📥

The test sets and the results of the runs are not in this repository: they are on Hugging Face,
[ComplexityInspector-test-dataset/ComplexityInspector-v1.0-dataset](https://huggingface.co/datasets/ComplexityInspector-test-dataset/ComplexityInspector-v1.0-dataset)
(tag `v1.0`). Fetch them first: every step below needs them, and the links to `data/` in these READMEs point to
the downloaded files.

```bash
bash download_data.sh            # everything, about 1.1 GB, into data/
bash download_data.sh round_2    # only the test sets the run scripts read
```

## Layout 🗂️

| Path | Content |
|---|---|
| [run_code_complexity_prediction.sh](run_code_complexity_prediction.sh) | runs a model on code complexity prediction and prints its scores |
| [run_problem_complexity_prediction.sh](run_problem_complexity_prediction.sh) | runs a model on problem complexity prediction and prints its scores |
| [run_common.sh](run_common.sh) | the part both run scripts share: arguments, settings, run folder names, the call to `eval.py` |
| [create_eval_env.sh](create_eval_env.sh) | creates the conda environment |
| [download_data.sh](download_data.sh) | downloads the test sets and the results of the runs from Hugging Face into `data/` |
| [src/](src/) | the source code ([README](src/README.md)): `complexity/` (grammar, normalizer, classes), `tasks/` (the two tasks and the harness), `models/` (the OpenAI, Anthropic and OpenRouter clients) |
| [data/](data/) | the test sets of the three cleaning rounds and the results of the runs, downloaded by `download_data.sh` ([README](data/README.md), also the dataset card on Hugging Face) |

Every folder of the code has a README, and every module, class and function a docstring.

## Quick start 🚀

```bash
bash create_eval_env.sh && conda activate bigobench-eval
bash download_data.sh round_2                                               # the test sets the run scripts read
export OPENAI_API_KEY=...
TINY=1 bash run_code_complexity_prediction.sh smoke gpt-4o-mini time     # smoke test on 5 problems
bash run_code_complexity_prediction.sh my-experiment gpt-4o-mini           # code complexity prediction
bash run_problem_complexity_prediction.sh my-experiment gpt-4o-mini        # problem complexity prediction
python src/tasks/metrics/summarize_results.py my-experiment                 # the table of all runs of the experiment
```

The arguments are `<experiment> <model> [time|space|both]`, and the settings are environment variables
(`bash run_code_complexity_prediction.sh -h` lists them). The test sets must be in `data/round_2/` first
(`bash download_data.sh round_2`; see [data/README.md](data/README.md)). Claude models are run with
`PROVIDER=anthropic` (see [src/models/anthropic_models/](src/models/anthropic_models/)), and open-weight models
through OpenRouter with `PROVIDER=openrouter` and the provider that serves them, `SERVED_BY` (see
[src/models/openrouter_models/](src/models/openrouter_models/)):

```bash
export OPENROUTER_API_KEY=...
PROVIDER=openrouter SERVED_BY=siliconflow/fp8 MAX_TOKENS=32768 THINKING=off \
    bash run_code_complexity_prediction.sh my-experiment qwen/qwen3-32b
```
Each experiment gets its own folder, `data/results/round_2/<date>_<experiment>/` (`round_2`: the round of the test sets);
running a command again with the same
experiment resumes it, and a finished run is never sent again. See [src/tasks/README.md](src/tasks/README.md) for the options, the
prompts, the scoring and the output files, and [src/complexity/README.md](src/complexity/README.md) for the
grammar and the complexity classes.

## Command-line reference 🧰

Every command is run from the project root; `-h` or `--help` prints its usage.

### Data 💾

```bash
bash download_data.sh [<path in the dataset> ...]
```

With no argument, everything (`round_1/`, `round_2/`, `round_3/`, `results/`); otherwise only the files under the
given paths, e.g. `round_2` or `results/round_3`. Files already present with the right content are skipped.

### Running a model 🤖

```bash
[settings] bash run_code_complexity_prediction.sh    <experiment> <model> [time|space|both]
[settings] bash run_problem_complexity_prediction.sh <experiment> <model> [time|space|both]
```

| Argument or setting | Values |
|---|---|
| `<experiment>` | required: the experiment the run belongs to; results go to `data/results/round_2/<date>_<experiment>/` |
| `<model>` | required: the model name sent to the API, e.g. `gpt-5-mini` or `qwen/qwen3-coder` |
| `time\|space\|both` | the subtask (default `both`: time, then space) |
| `PROVIDER` | `openai` (default), `anthropic` or `openrouter` |
| `EFFORT` | `anthropic` only: `low`, `medium`, `high`, `xhigh` or `max`, with adaptive thinking; unset: the model's default |
| `SERVED_BY` | `openrouter` only, required: the provider slug, e.g. `deepinfra/fp8` |
| `THINKING` | `openrouter` only: `on` or `off`; unset: the model's default |
| `MAX_TOKENS` | maximum output tokens per answer, thinking included (default 16384) |
| `AT_K` | the largest k of pass@k: `1` (default), `2`, `5`, `10` or `100`; see pass@k in v1.0 below |
| `CONCURRENCY` | parallel requests (default 16) |
| `TINY=1` | smoke test on the first 5 problems |

**pass@k in v1.0.** v1.0 is evaluated and reported with pass@1 (`AT_K=1`, the default); the paper's results
use only pass@1. `AT_K` above 1 runs, but its reporting is incomplete: problem complexity prediction writes
pass@1 to pass@k to `temp_results.json`; code complexity prediction reports per-problem scores only for pass@1
and pass@k (`postprocessed_results.json`); the summary table shows pass@1 only. Full pass@k support is planned
for a later version.

Both scripts call the harness, which can also be run directly on one task and one subtask:

```bash
python src/tasks/eval.py --task code_complexity_prediction|problem_complexity_prediction --subtask time|space \
    --test_set <test set .jsonl> --model <model> --dump_dir <run folder> \
    [--at_k 1|2|5|10|100] [--tiny] [--provider openai|anthropic|openrouter] [--effort <effort>] \
    [--served_by <slug>] [--thinking on|off] [--max_tokens <N>] [--concurrency <N>]
```

### Scoring and analysis 📊

| Command | What it does |
|---|---|
| `python src/tasks/metrics/summarize_results.py <experiment> [--round round_2\|round_3] [--tiny] [--csv <file>]` | one table of all runs of an experiment: pass@1 of both tasks, time and space, and the shares of parse errors and unsupported answers |
| `python src/tasks/metrics/analyze_results.py <experiment> [--round round_2\|round_3] [--out_dir <folder>]` | figures and `summary.md` of both tasks (default `--out_dir`: the experiment's `analysis/`; needs matplotlib) |
| `python src/tasks/metrics/score_code_run.py <results .jsonl> <run folder> <test set .jsonl> time\|space [--at_k <k>]` | the per-problem pass@k of a code complexity prediction run, written to `postprocessed_results.json` (called by `run_code_complexity_prediction.sh`) |
| `python src/tasks/metrics/score_problem_run.py <results .jsonl>` | pass@1 of a problem complexity prediction run and its answers against the best known complexity (called by `run_problem_complexity_prediction.sh`) |

`<experiment>` is the experiment's name (the newest `data/results/<round>/<date>_<name>/`), its folder name, or
a path. See [src/tasks/README.md](src/tasks/README.md) and [src/tasks/metrics/README.md](src/tasks/metrics/README.md)
for the details.

<a id="models"></a>

## Models 🧠

Any model of the three providers can be run: nothing restricts the model names. The table lists the models of the
LLM4Code runs, with their settings. It is indicative, as of the runs (October 2026): OpenRouter providers, their
precision and their limits change, so check them before a run (see
[src/models/openrouter_models/](src/models/openrouter_models/README.md#choosing-a-provider)).

| `PROVIDER` | Model | Settings | Notes |
|---|---|---|---|
| `openai` | `gpt-4o-mini` | | |
| `openai` | `gpt-5-mini` | | reasoning model |
| `openai` | `gpt-6-luna` | | reasoning model |
| `anthropic` | `claude-sonnet-5` | `EFFORT=low`; `EFFORT=high` | the same model at two efforts |
| `openrouter` | `meta-llama/llama-3.1-8b-instruct` | `SERVED_BY=deepinfra/fp8` | the same family as Llama 3.3 70B, at 8B; fp8. |
| `openrouter` | `meta-llama/llama-3.3-70b-instruct` | `SERVED_BY=novita/bf16`, `MAX_TOKENS=4096` | the provider allows at most 11,059 output tokens |
| `openrouter` | `qwen/qwen3-coder` | `SERVED_BY=venice/fp8` | Qwen3-Coder 480B-A35B, the code specialist; no thinking mode |
| `openrouter` | `qwen/qwen3-235b-a22b-2507` | `SERVED_BY=venice/fp8` | Qwen3 235B-A22B Instruct 2507, the general model of the same generation; no thinking mode; the same provider and precision as Qwen3-Coder |
| `openrouter` | `deepseek/deepseek-chat-v3-0324` | `SERVED_BY=siliconflow/fp8` | fp8 is the precision DeepSeek V3 was released in |
| `openrouter` | `deepseek/deepseek-r1-0528` | `SERVED_BY=siliconflow/fp8`, `MAX_TOKENS=32768` | reasoning model, trained from the same base as V3 |

The temperature is 1 for every model. All settings are part of the result folder names (see
[data/results/README.md](data/results/README.md)).

<a id="final-runs-llm4code"></a>

### Final runs (LLM4Code) 🏁

One command per model and task, all in the experiment `llm4code-v6` (promptv6, pass@1). Each command can be run
on its own, in any order, and run again to resume.

```bash
bash run_code_complexity_prediction.sh    llm4code-v6 gpt-4o-mini
bash run_problem_complexity_prediction.sh llm4code-v6 gpt-4o-mini
bash run_code_complexity_prediction.sh    llm4code-v6 gpt-5-mini
bash run_problem_complexity_prediction.sh llm4code-v6 gpt-5-mini
bash run_code_complexity_prediction.sh    llm4code-v6 gpt-6-luna
bash run_problem_complexity_prediction.sh llm4code-v6 gpt-6-luna

PROVIDER=anthropic EFFORT=low  MAX_TOKENS=64000 bash run_code_complexity_prediction.sh    llm4code-v6 claude-sonnet-5
PROVIDER=anthropic EFFORT=low  MAX_TOKENS=64000 bash run_problem_complexity_prediction.sh llm4code-v6 claude-sonnet-5
PROVIDER=anthropic EFFORT=high MAX_TOKENS=64000 bash run_code_complexity_prediction.sh    llm4code-v6 claude-sonnet-5
PROVIDER=anthropic EFFORT=high MAX_TOKENS=64000 bash run_problem_complexity_prediction.sh llm4code-v6 claude-sonnet-5

PROVIDER=openrouter SERVED_BY=deepinfra/fp8                    bash run_code_complexity_prediction.sh    llm4code-v6 meta-llama/llama-3.1-8b-instruct
PROVIDER=openrouter SERVED_BY=deepinfra/fp8                    bash run_problem_complexity_prediction.sh llm4code-v6 meta-llama/llama-3.1-8b-instruct
PROVIDER=openrouter SERVED_BY=novita/bf16 MAX_TOKENS=4096      bash run_code_complexity_prediction.sh    llm4code-v6 meta-llama/llama-3.3-70b-instruct
PROVIDER=openrouter SERVED_BY=novita/bf16 MAX_TOKENS=4096      bash run_problem_complexity_prediction.sh llm4code-v6 meta-llama/llama-3.3-70b-instruct
PROVIDER=openrouter SERVED_BY=venice/fp8                       bash run_code_complexity_prediction.sh    llm4code-v6 qwen/qwen3-coder
PROVIDER=openrouter SERVED_BY=venice/fp8                       bash run_problem_complexity_prediction.sh llm4code-v6 qwen/qwen3-coder
PROVIDER=openrouter SERVED_BY=venice/fp8                       bash run_code_complexity_prediction.sh    llm4code-v6 qwen/qwen3-235b-a22b-2507
PROVIDER=openrouter SERVED_BY=venice/fp8                       bash run_problem_complexity_prediction.sh llm4code-v6 qwen/qwen3-235b-a22b-2507
PROVIDER=openrouter SERVED_BY=siliconflow/fp8                  bash run_code_complexity_prediction.sh    llm4code-v6 deepseek/deepseek-chat-v3-0324
PROVIDER=openrouter SERVED_BY=siliconflow/fp8                  bash run_problem_complexity_prediction.sh llm4code-v6 deepseek/deepseek-chat-v3-0324
PROVIDER=openrouter SERVED_BY=siliconflow/fp8 MAX_TOKENS=32768 bash run_code_complexity_prediction.sh    llm4code-v6 deepseek/deepseek-r1-0528
PROVIDER=openrouter SERVED_BY=siliconflow/fp8 MAX_TOKENS=32768 bash run_problem_complexity_prediction.sh llm4code-v6 deepseek/deepseek-r1-0528

python src/tasks/metrics/summarize_results.py llm4code-v6     # the table of all models
```

These runs used the round-1 test sets, and were then rescored without asking the models again: on the round-2
test sets in
`data/results/round_2/2026-10-08_llm4code-v6/`, and on the round-3 subsets in
`data/results/round_3/2026-10-08_llm4code-v6/`. These two folders are the results of the paper; the round-1
scores are not included.

### Reproducing the paper's results 🔁

The included results can be summarized and analyzed without any API key:

```bash
bash download_data.sh                                                          # test sets and results, about 1.1 GB
python src/tasks/metrics/summarize_results.py llm4code-v6                      # the table of all models, round 2
python src/tasks/metrics/summarize_results.py llm4code-v6 --round round_3      # the same on the round-3 subsets
python src/tasks/metrics/analyze_results.py llm4code-v6 --out_dir <folder>     # figures and summary.md, round 2
```

`analyze_results.py` writes to the experiment's `analysis/` folder unless `--out_dir` is given; the included
`analysis/` folders hold its output for both rounds.

## License ⚖️

Everything in this repository, code and data, is licensed under CC BY-NC 4.0 (see [LICENSE.md](LICENSE.md)),
the license of BigO(Bench), from which part of the code and all the data are derived. Some files contain code
adapted from BigO(Bench) (Copyright (c) Meta Platforms, Inc. and affiliates): `create_eval_env.sh`,
`src/tasks/base_task.py`, `src/tasks/code_complexity_prediction.py`,
`src/tasks/problem_complexity_prediction.py`, `src/tasks/runner.py`, `src/tasks/utils.py` and
`src/tasks/metrics/score_code_run.py`. The other files are new.

Changes made to BigO(Bench):

- **Harness:** the tasks, the runner and the model clients were rewritten; the complexity generation task was
  removed.
- **Scorer:** new. Answers follow a formal grammar and are normalized and compared asymptotically by
  `src/complexity/complexity_classes.py`, which replaces BigO(Bench)'s scoring of complexity answers.
- **Problem complexity prediction:** a new task, built from the solution test sets.
- **Test sets:** cleaned in three rounds ([data/README.md](data/README.md)). Round 1 states the
  variables in every problem description and renames letters to match; round 2 corrects labels whose
  variables were bound wrongly; round 3 is a subset of round 2 without the rows whose labels a full check did
  not judge correct and the problems with tied variables.

BigO(Bench)'s problems and solutions come from CodeContests (Li et al., 2022), whose non-code materials are
licensed under CC BY 4.0.

## Citation 📚

If you use ComplexityInspector(Bench), please cite:

```
@inproceedings{fu2027sound,
      title={Sound Asymptotic Comparison Engine for Benchmarking {LLM} Complexity Predictions},
      author={Yang Fu and Soheb Khan},
      booktitle={Proceedings of the 4th International Workshop on Large Language Models for Code (LLM4Code 2027), co-located with ICSE 2027},
      year={2027},
      note={To appear},
}
```

The problems, solutions and original labels come from BigO(Bench):

```
@misc{chambon2025bigobenchllmsgenerate,
      title={BigO(Bench) -- Can LLMs Generate Code with Controlled Time and Space Complexity?},
      author={Pierre Chambon and Baptiste Roziere and Benoit Sagot and Gabriel Synnaeve},
      year={2025},
      eprint={2503.15242},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2503.15242},
}
```

BigO(Bench) builds on CodeContests:

```
@article{li2022alphacode,
      title={Competition-level code generation with AlphaCode},
      author={Yujia Li and David Choi and Junyoung Chung and Nate Kushman and Julian Schrittwieser and R{\'e}mi Leblond and Tom Eccles and James Keeling and Felix Gimeno and Agustin Dal Lago and Thomas Hubert and Peter Choy and Cyprien de Masson d'Autume and Igor Babuschkin and Xinyun Chen and Po-Sen Huang and Johannes Welbl and Sven Gowal and Alexey Cherepanov and James Molloy and Daniel J. Mankowitz and Esme Sutherland Robson and Pushmeet Kohli and Nando de Freitas and Koray Kavukcuoglu and Oriol Vinyals},
      journal={Science},
      volume={378},
      number={6624},
      pages={1092--1097},
      year={2022},
      doi={10.1126/science.abq1158},
}
```
