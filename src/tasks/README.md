# Tasks and evaluation harness (`src/tasks`)

This folder holds the two tasks of ComplexityInspector(Bench), the harness that runs them against a model, and
the scoring of the results. It is derived from the evaluation harness of
[BigO(Bench)](https://github.com/facebookresearch/BigOBench).

| Task | The model sees | It answers | Ground truth | One prompt per |
|---|---|---|---|---|
| `code_complexity_prediction` | problem description + one human solution | the time or space complexity of that solution | the solution's label | solution (640 time, 636 space) |
| `problem_complexity_prediction` | problem description only | the best time or space complexity a solution can achieve | the best label among the problem's solutions | problem (278 time, 278 space) |

Both ask for one big-O expression written in a formal grammar, and score it by exact comparison of normal forms
with the ground truth.

## Contents

| Path | Role |
|---|---|
| [code_complexity_prediction.py](code_complexity_prediction.py) | code complexity prediction: prompt, selection of examples, scoring |
| [problem_complexity_prediction.py](problem_complexity_prediction.py) | problem complexity prediction: prompt, comparison with the best known complexity, selection, scoring |
| [base_task.py](base_task.py) | `ComplexityPredictionTask`, the base class of both tasks (time or space, pass@k, `--tiny`), `PROMPT_VERSION`, `clean_answer` |
| [utils.py](utils.py) | pass@k helpers: number of samples, duplication of prompts, aggregation, the unbiased estimator |
| [runner.py](runner.py) | running a task: task ids, sending the prompts in parallel, result rows, partial and final files, metrics |
| [eval.py](eval.py) | the command-line entry point: runs one task on one model, writes the parameters, rows and metrics |
| [metrics/](metrics/) | per-problem scores of code complexity prediction, and the comparison and analysis of runs ([README](metrics/README.md)) |

The run scripts, the environment script and the download script are in the project root; the grammar and the
normalization are in [../complexity/](../complexity/).

## Setup

1. A conda environment with Python 3.10, created by [create_eval_env.sh](../../create_eval_env.sh), or by hand:
   ```bash
   pip install numpy tenacity openai anthropic httpx fire matplotlib
   ```
   It runs on Linux and macOS.
2. The test sets in `data/round_2/`, downloaded by `bash download_data.sh round_2` (see
   [data/README.md](../../data/README.md)).
3. A model. For the OpenAI API, `export OPENAI_API_KEY=...`. For a Claude model,
   `export ANTHROPIC_API_KEY=...` and set `PROVIDER=anthropic` (see
   [../models/anthropic_models/](../models/anthropic_models/)). For an open-weight model,
   `export OPENROUTER_API_KEY=...` and set `PROVIDER=openrouter` and `SERVED_BY` (see
   [../models/openrouter_models/](../models/openrouter_models/)).

## Running

The run scripts can be called from any folder:

```bash
[settings] bash run_code_complexity_prediction.sh    <experiment> <model> [time|space|both]
[settings] bash run_problem_complexity_prediction.sh <experiment> <model> [time|space|both]
```

One command runs one model on one task (both subtasks by default). Both scripts share
[run_common.sh](../../run_common.sh): the arguments, the settings, the run folder name and the call to
`eval.py`. Every run belongs to an **experiment**, the first argument, e.g. `llm4code-v6`. All its results go to
one folder, `data/results/round_2/<date>_<experiment>/` (`round_2`: the cleaning round of the test sets), dated
the day the experiment starts. Later commands with the same
experiment reuse that folder, also on later days, so several models and tasks can be collected in one experiment
and an interrupted run resumes. A new experiment name starts a new folder.

The temperature is fixed at 1 for every model: OpenAI and Claude models use their default, 1, which most recent
models do not let you change, and OpenRouter requests send `temperature=1` and `top_p=1` (see
[../models/](../models/)). Reasoning models need no special setting.

| Variable | Effect |
|---|---|
| `PROVIDER` | `openai` (default), `anthropic` (Claude models; see [../models/anthropic_models/](../models/anthropic_models/)) or `openrouter` (open-weight models; see [../models/openrouter_models/](../models/openrouter_models/)) |
| `EFFORT` | Anthropic provider only: `low`, `medium`, `high`, `xhigh` or `max`, sent with adaptive thinking; unset leaves the model's default effort and thinking |
| `SERVED_BY` | OpenRouter provider only, required: the provider every request is pinned to, as an OpenRouter provider slug, e.g. `deepinfra/fp8` |
| `THINKING` | OpenRouter provider only: `on` or `off`, to turn reasoning on or off for hybrid models such as `qwen/qwen3-32b`; unset leaves the model's default |
| `MAX_TOKENS` | maximum output tokens per answer, thinking included; default 16384. Use 64000 or more at high effort (but no more than the model's limit, e.g. 16384 for `gpt-4o-mini`). An answer cut off by the limit is logged as `TRUNCATED` and usually scored as a parse error. |
| `AT_K` | the largest k of pass@k: `1` (default), `2`, `5`, `10` or `100`; for k > 1 each prompt is sent 2 * k times, and the folder name has `at<k>`; see pass@k in v1.0 below |
| `TINY=1` | smoke test on the first 5 problems |
| `CONCURRENCY` | parallel requests, default 16 |

While a run is sending requests, every answer prints a progress line, e.g.
`code_complexity_prediction/time_at_1: 111/640 answers (17%), 0 without answer, 12m03s elapsed, ~57m25s left`
(answers saved before an interruption are counted; the time left is estimated from this run's speed).

`--help` prints the settings and examples. A setting that does not apply to the chosen provider (e.g. `EFFORT` with
`PROVIDER=openai`), an unknown value, or a missing test set stops the script with an error before any request.

```bash
TINY=1 bash run_problem_complexity_prediction.sh smoke gpt-4o-mini                     # 10 calls
bash run_code_complexity_prediction.sh demo gpt-4o-mini                                 # 1,276 calls
bash run_problem_complexity_prediction.sh demo gpt-5-mini                               # 556 calls
AT_K=5 bash run_problem_complexity_prediction.sh demo gpt-4o-mini time                  # 2,780 calls: pass@1, @2, @5
PROVIDER=anthropic EFFORT=high bash run_problem_complexity_prediction.sh demo claude-opus-5-5
PROVIDER=openrouter SERVED_BY=siliconflow/fp8 bash run_code_complexity_prediction.sh demo deepseek/deepseek-chat-v3-0324
```

The commands of the LLM4Code runs are listed in the main [README](../../README.md#final-runs-llm4code).

### Comparing models

Each model is run by its own commands. One table compares all the runs of an experiment: pass@1 per task and
subtask, with the shares of parse errors and unsupported answers:
`python src/tasks/metrics/summarize_results.py <experiment> [--tiny] [--csv <file>]` (see [metrics/](metrics/)).

Inside the experiment folder, each model and setting gets a self-describing folder (see [data/results/README.md](../../data/results/README.md)):

```
data/results/round_2/<date>_<experiment>/code_complexity_prediction/<model>/<time|space>_cleaned_promptv6[_tiny]_at<k>_temp1[_maxtokens<N>][_thinkadaptive_effort<E>|_effortdefault][_servedby<S>_think<on|off|default>]/
data/results/round_2/<date>_<experiment>/problem_complexity_prediction/<model>/<time|space>_best_promptv6[_tiny]_at<k>_temp1[_maxtokens<N>][_thinkadaptive_effort<E>|_effortdefault][_servedby<S>_think<on|off|default>]/
```

`<model>` has `/` replaced by `__`. `temp1` is the temperature, 1. `_maxtokens<N>` appears when `MAX_TOKENS` is set.
Anthropic runs end in `_thinkadaptive_effort<E>`, or `_effortdefault` when `EFFORT` is unset. OpenRouter runs end
in `_servedby<S>_think<on|off|default>`, where `<S>` is `SERVED_BY` with `/` replaced by `-`. `promptv6` is the
prompt version.

**A finished run is never repeated.** `eval.py` reuses the results already in a folder, so a re-run with the
same settings only prints the old scores. An interrupted run resumes where it stopped. When the prompt changes,
give new runs a new folder name: change `PROMPT_VERSION` in [base_task.py](base_task.py), which the run scripts read.

`eval.py` can also be called directly, from the project root:

```bash
python -u src/tasks/eval.py --task problem_complexity_prediction --subtask time \
    --test_set data/round_2/problem_time_complexity_test_set.jsonl \
    --model gpt-4o-mini --dump_dir data/results/<folder> [--tiny] [--at_k 1]
```

The module docstring of [eval.py](eval.py) lists every option; there is no decoding option, since the
temperature is fixed at 1. A run is named `<task>/<time|space>[_tiny]_at_<k>` (e.g.
`code_complexity_prediction/time_tiny_at_1`), which names its results file and its metrics. `--at_k` is 1, 2, 5,
10 or 100; for k > 1, each prompt is sent 2 * k times, and pass@1 to pass@k are reported.

**pass@k in v1.0.** v1.0 is evaluated and reported with pass@1 (`AT_K=1`, the default); the paper's results
use only pass@1. `AT_K` above 1 runs, but its reporting is incomplete: problem complexity prediction writes
pass@1 to pass@k to `temp_results.json`; code complexity prediction reports per-problem scores only for pass@1
and pass@k (`postprocessed_results.json`); the summary table shows pass@1 only. Full pass@k support is planned
for a later version.

## The prompts

Each task has one prompt for time and one for space, `PROMPT_TEMPLATES["time"]` and `PROMPT_TEMPLATES["space"]` at
the top of its task file, so that each prompt states only the conventions that apply to it. Both are assembled
from shared parts, and the parts they share are the same text. They contain:

1. The BigO(Bench) instructions: worst case over all inputs of the right data types that do not crash the code;
   ignore the size limits in the statement. Unlike the original, the inputs satisfy the statement's other
   constraints (signs, orderings such as `a ≤ n`), so that a solution cannot be made to loop forever by an input
   the statement rules out. In the solution prompt, fixed per-line counts are the one exception (see below).
2. The problem description, which ends with its variables list. The solution prompt also contains the code.
3. Explicit cost conventions:

   | Convention | Time prompt | Space prompt |
   |---|---|---|
   | **Input** | reading it with `input()` takes no time; only what the code does with it counts | the strings returned by `input()` take no memory; `list(map(int, input().split()))` takes linear memory |
   | **Output** | — | printed output takes no memory; only data the code keeps counts (e.g. answers built before printing) |
   | **Numbers** (integers or floats) | arithmetic and comparisons take constant time | constant memory, whatever the value: a counter up to n is O(1), not O(log(n)) |
   | **Fixed per-line counts**, such as "each line contains three integers", listed as variables | solution prompt: a constant if the code unpacks exactly that many values (`a, b, c = map(...)`), a variable if it reads the whole line into a list; problem prompt: always a constant | the same |
   | **Test cases** | time covers all test cases | memory reused from one test case to the next is counted once |
4. The answer format: the grammar and its rules (`ANSWER_FORMAT_INSTRUCTIONS` in `complexity_classes.py`).
   Answers must use `*`, parentheses after `log` and around an exponent that is not a single atom, no constant
   factors or lower-order terms, and only the listed variables, written as listed. The rules also say
   explicitly what is not allowed:
   - subtraction, and division other than a constant fraction such as `^(1/2)`;
   - functions other than `log` (`sqrt`, `min`, `max`, ...) and symbols such as `²`, with `^(1/2)` for a square root
     and `n+m` for `max(n, m)`;
   - variables of the model's own.

The grammar (`GRAMMAR` in `complexity_classes.py`):

```
<complexity> ::= "O" "(" <expr> ")"
<expr> ::= <term>
         | <expr> "+" <term>
<term> ::= <power>
         | <term> "*" <power>
<power> ::= <atom>
          | <power> "^" <atom>
<atom> ::= <variable>
         | <positive-integer>
         | "(" <positive-rational> ")"
         | "log" "(" <expr> ")"
         | "(" <expr> ")"
<variable> ::= <letter>
<positive-rational> ::= <positive-integer> "/" <positive-integer>
<positive-integer> ::= <nonzero-digit>
                     | <nonzero-digit> <digits>
<digits> ::= <digit>
           | <digit> <digits>
<nonzero-digit> ::= "1" | "2" | "3" | "4" | "5"
                  | "6" | "7" | "8" | "9"
<digit> ::= "0" | <nonzero-digit>
<letter> ::= "a" | "b" | "c" | ... | "z"
```

Whitespace between tokens is ignored. An exponent is an atom: `n^2`, `2^n`, `n^(1/2)` (a square root),
`2^(n+m)`. `^` groups from the left, so `2^n^2` is `(2^n)^2`. Positive integers and fractions in parentheses are
allowed anywhere (`O(2*n+1)` is legal and equals `O(n)`); there is no subtraction or other division.

## Scoring

For each answer, the task's `evaluate()`:

1. removes any `<think>...</think>` block;
2. parses the whole remaining text with the grammar. Nothing is extracted from free text, so
   `The answer is O(n)` is a parse error (id -1);
3. checks that it is in the fragment F of supported expressions; an answer in the grammar but outside F
   (`O(log(log(n)))`, `O(n^m)`, `O(n*(k+log(n)))`), or with `log(1)`, or with a value beyond the limits, is
   unsupported (id -2);
4. normalizes it in five passes (see [../complexity/README.md](../complexity/README.md)): constant factors,
   constant terms and dominated terms are dropped, powers and logs of sums are split (`(n+m)^2` becomes
   `n^2+m^2`, `log(2*n^2)` becomes `log(n)`), exponents kept exact (`2^(2*n)` is not `2^n`, but `4^n` is
   `2^(2*n)`), and variables never renamed;
5. classifies it into a registry id and compares its normal form with the ground truth's
   (`Complexity.same_as`). `pass_at_1` is 100 if they are identical, 0 otherwise.

**Code complexity prediction** is then aggregated per problem by
[metrics/score_code_run.py](metrics/score_code_run.py), which the
run script calls: `pass@1` is the average over problems of the average accuracy over the problem's solutions,
saved in `postprocessed_results.json`.

**Problem complexity prediction** has one row per problem, so `pass@1` is the plain accuracy; the run script
prints it, and `eval.py` saves it in `temp_results.json`. Each row also says how the answer relates to the best
known complexity (`predicted_vs_best`, from `compare_to_best`):

| Value | Meaning |
|---|---|
| `equivalent` | correct: the same normal form |
| `lower` | proven to grow strictly slower than the best known complexity: usually the model claims a better solution than any known one |
| `higher` | proven to grow strictly faster |
| `incomparable` | proven that neither grows within O() of the other, e.g. different variables |
| `unknown` | no relation proven |
| `parse error` | not in the grammar |
| `unsupported` | in the grammar, but outside the fragment F |

The analysis ([metrics/analyze_results.py](metrics/analyze_results.py)) puts every answer of both tasks in these
seven outcomes, against the label in code complexity prediction.

## Output files

Each results folder contains:

| File | Content |
|---|---|
| `eval_params.json` | the options of the run, the git commit of the code (`-dirty` if it had uncommitted changes), the prompt version and the date |
| `eval_results/<task>/<task name>-<test set>.jsonl` | one row per answer (see below) |
| `eval_results/<task>/<task name>-<test set>/0.jsonl` | partial results while a run is in progress, used to resume |
| `temp_results.json` | metrics averaged over all answers, from `eval.py` |
| `postprocessed_results.json` | per-problem scores (code complexity prediction only) |

### Result rows

One JSON object per answer. For code complexity prediction:

```jsonc
{
  "pass_at_1": 0.0,                       // 100.0 if correct, 0.0 otherwise
  "answer": "O(n)",                       // the model's answer, exactly as returned
  "predicted_complexity": {"class_id": 4, "variables": ["n"], "expression": "O(n)"},  // normal form; class_id -1 (parse error) or -2 (unsupported) and expression null if not legal
  "predicted_parse_error": null,          // why the answer is a parse error or unsupported; null if legal
  "true_complexity": {"class_id": 7, "variables": ["n"], "expression": "O(n^2)"},    // the label, classified the same way
  "problem_id": "1820", "problem_name": "1199_A. City Day",
  "solution_id": "1820_122_0",            // <solution_id>_<sample index>
  "raw": {"task_id": "c9c6a816...", "sample": 0},  // identifies the answer; used to resume a run
  "dialog": [                             // the whole conversation: the prompt and the answer
    {"source": "user", "body": "Provide the time complexity for ...", ...},
    {"source": "assistant", "body": "O(n)", ...}
  ]
}
```

Problem complexity prediction rows have the same fields, without `solution_id`, and add `predicted_vs_best` (see
Scoring), `known_complexities` (the labels of the problem's solutions), `best_solution_ids` and
`mirror_problem_ids`; the sample index is in `raw.sample`.

The fields are those returned by each task's `evaluate()`, plus `dialog` and `raw`, added by the harness.

## How the harness works

`eval.py` builds the task and the model client (`OpenAIGen`, `AnthropicGen` or `OpenRouterGen`, in
[../models/](../models/)), then `run_task` in [runner.py](runner.py) reads the test set, gives every row its id
(`task_id`, an md5 hash of the row), lets the task select the examples (each repeated n_samples times), skips
those already answered, and sends the prompts through the client's `call_chat` in `--concurrency` parallel
threads. Each answer is scored by the task as soon as it arrives, and its row is appended to the partial file,
which is merged into the final results file when every example has a row.

Every client retries only transient errors (connection, timeout, rate limit, server error): up to 3 attempts,
with waits of 30 to 600 s. A request that still fails gets no result row (`NO ANSWER` in the log); the partial
file is then not merged, and `eval.py` exits with an error, so the run script stops. Running the same command
again sends only the requests without a row. Any other API error (e.g. a wrong model name or a rejected
parameter) stops the run at once (see [../models/](../models/)). So every result row holds an answer the model
actually gave.

## Known limitations

- **Label noise.** Labels come from the BigO(Bench) dynamic complexity framework and contain errors, mainly an
  inconsistent treatment of the number of test cases and fixed per-line counts that grow in some labels. Round 2
  corrected the labels whose variables were bound wrongly; round 3 is the subset without the labels a full check
  did not judge correct (see [data/round_3/README.md](../../data/round_3/README.md)).
- **"Best known" is only the best of the problem's test-set solutions** (usually 2), not the true optimum, so
  some `lower` answers are correct. This is an inherent difficulty of labeling problem complexity because the optimal complexities of many problems are still open problems.
- **Fragment, normalization and comparison gaps.** An answer in the grammar but outside the fragment F (e.g.
  `O(log(log(n)))`, `O(n^m)`, `O(n*(k+log(n)))`) is unsupported, although the prompt does not mention F. Normal
  forms are unique up to Θ for one variable; with several variables, a term dominated by a sum in a way the rules
  do not see may be kept (`n^2*m` beside `n^3+n*m^2`). Whatever cannot be proven is unknown (see
  [../complexity/](../complexity/)).
