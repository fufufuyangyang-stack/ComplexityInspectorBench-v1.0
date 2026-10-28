# The part shared by run_code_complexity_prediction.sh and run_problem_complexity_prediction.sh;
# sourced by them, not run on its own.
#
# Arguments: <experiment> <model> [time|space|both]
#   <experiment>  required: the experiment this run belongs to, e.g. llm4code-v6. Results go to
#                 data/results/round_2/<date>_<experiment>/ (round_2: the round of the test sets),
#                 dated the day the experiment starts; the newest folder with that name is reused,
#                 so a run resumes where it stopped and several models and tasks can be collected
#                 in one experiment
#   <model>       required: the model name sent to the API, e.g. gpt-5-mini or qwen/qwen3-32b
#   time|space|both  the subtask (default: both, time then space)
#
# Settings (environment variables):
#   PROVIDER      openai (default), anthropic, or openrouter (open-weight models)
#   EFFORT        anthropic only: low, medium, high, xhigh or max, with adaptive thinking;
#                 unset = the model's default effort and thinking
#   SERVED_BY     openrouter only, required: the provider the requests are pinned to, as an
#                 OpenRouter provider slug, e.g. deepinfra/fp8 (see src/models/openrouter_models/)
#   THINKING      openrouter only: on or off, to turn reasoning on or off for hybrid models
#                 (e.g. qwen/qwen3-32b); unset = the model's default
#   MAX_TOKENS    maximum output tokens per answer, thinking included (default 16384;
#                 use 64000 or more at high effort, but no more than the model's limit)
#   AT_K          the largest k of pass@k: 1 (default), 2, 5, 10 or 100; for k > 1 each prompt
#                 is sent 2 * k times
#   CONCURRENCY   parallel requests (default 16)
#   TINY=1        smoke test: only the first 5 problems
#
# API keys: OPENAI_API_KEY for openai, ANTHROPIC_API_KEY for anthropic, OPENROUTER_API_KEY for
# openrouter. The temperature is fixed at 1 for every model (see src/models/).
#
# Run folders, one per model, setting and subtask, inside the experiment's folder:
#   data/results/round_2/<date>_<experiment>/<task>/<model>/<time|space>_<cleaned|best>_<prompt>[_tiny]_at<k>_temp1[_maxtokens<N>][_thinkadaptive_effort<E>|_effortdefault][_servedby<S>_think<on|off|default>]/
# where <model> has "/" replaced by "__", "cleaned" and "best" name the test sets of the two
# tasks (data/round_2/), <prompt> is the prompt version (PROMPT_VERSION in src/tasks/base_task.py),
# _maxtokens<N> appears when MAX_TOKENS is set, the effort part for anthropic only, and the
# served-by and thinking parts for openrouter only (<S> is SERVED_BY with "/" replaced by "-").
# See data/results/README.md.
#
# The sourcing script sets TASK (code or problem) and SET_TAG (cleaned or best), and defines
# run_scores <time|space> <test set> <run folder> <results file>, which prints the scores of a
# finished run.

die() { echo "Error: $*" >&2; exit 1; }

# ===========================================================================
# 1. Arguments and settings
# ===========================================================================

usage() {
    sed -n '2,/^$/s/^# \{0,1\}//p' "$0"
    echo
    sed -n '/^# Arguments:/,/^# See data\/results/s/^# \{0,1\}//p' "$(dirname "$0")/run_common.sh"
}
if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    usage
    exit 0
fi
if [ $# -lt 2 ]; then
    usage >&2
    exit 1
fi

EXPERIMENT="$1"
MODEL="$2"
SUBTASK="${3:-both}"
PROVIDER="${PROVIDER:-openai}"
EFFORT="${EFFORT:-}"
SERVED_BY="${SERVED_BY:-}"
THINKING="${THINKING:-}"
MAX_TOKENS="${MAX_TOKENS:-}"
AT_K="${AT_K:-1}"
CONCURRENCY="${CONCURRENCY:-16}"
TINY="${TINY:-0}"

[[ "$EXPERIMENT" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || die "the experiment name may only contain letters, digits, '.', '_' and '-', not '$EXPERIMENT'"
[ -n "$MODEL" ] || die "the model name is empty"
case "$SUBTASK" in
    time|space|both) ;;
    *) die "unknown subtask '$SUBTASK' (expected time, space or both)" ;;
esac
if [ -n "$MAX_TOKENS" ] && ! [[ "$MAX_TOKENS" =~ ^[1-9][0-9]*$ ]]; then
    die "MAX_TOKENS must be a positive integer, not '$MAX_TOKENS'"
fi
case "$AT_K" in
    1|2|5|10|100) ;;
    *) die "unknown AT_K '$AT_K' (expected 1, 2, 5, 10 or 100)" ;;
esac
[ -z "$EFFORT" ] || [ "$PROVIDER" = "anthropic" ] || die "EFFORT is only used with PROVIDER=anthropic"
[ -z "$SERVED_BY$THINKING" ] || [ "$PROVIDER" = "openrouter" ] || die "SERVED_BY and THINKING are only used with PROVIDER=openrouter"
case "$PROVIDER" in
    openai) ;;
    anthropic)
        case "$EFFORT" in
            ""|low|medium|high|xhigh|max) ;;
            *) die "unknown EFFORT '$EFFORT' (expected low, medium, high, xhigh or max)" ;;
        esac ;;
    openrouter)
        [ -n "$SERVED_BY" ] || die "set SERVED_BY to an OpenRouter provider slug, e.g. deepinfra/fp8 (see src/models/openrouter_models/README.md)"
        [[ "$SERVED_BY" =~ ^[a-z0-9][a-z0-9./-]*$ ]] || die "SERVED_BY must be an OpenRouter provider slug such as deepinfra/fp8, not '$SERVED_BY'"
        case "$THINKING" in
            ""|on|off) ;;
            *) die "unknown THINKING '$THINKING' (expected on or off)" ;;
        esac ;;
    *) die "unknown PROVIDER '$PROVIDER' (expected openai, anthropic or openrouter)" ;;
esac

# Run from the project root, so the scripts can be called from anywhere.
cd "$(dirname "$0")"

# ===========================================================================
# 2. Options of eval.py and the run folder name
# ===========================================================================

MODEL_ARGS=(--model "$MODEL" --provider "$PROVIDER" --at_k "$AT_K" --concurrency "$CONCURRENCY")
[ -z "$EFFORT" ] || MODEL_ARGS+=(--effort "$EFFORT")
[ -z "$SERVED_BY" ] || MODEL_ARGS+=(--served_by "$SERVED_BY")
[ -z "$THINKING" ] || MODEL_ARGS+=(--thinking "$THINKING")
[ -z "$MAX_TOKENS" ] || MODEL_ARGS+=(--max_tokens "$MAX_TOKENS")

TINY_TAG=""
if [ "$TINY" = "1" ]; then
    TINY_TAG="_tiny"
    MODEL_ARGS+=(--tiny)
fi
MAX_TOKENS_TAG=""
[ -z "$MAX_TOKENS" ] || MAX_TOKENS_TAG="_maxtokens${MAX_TOKENS}"
EFFORT_TAG=""
if [ "$PROVIDER" = "anthropic" ]; then
    EFFORT_TAG="_thinkadaptive_effort${EFFORT}"
    [ -n "$EFFORT" ] || EFFORT_TAG="_effortdefault"
fi
OPENROUTER_TAG=""
if [ "$PROVIDER" = "openrouter" ]; then
    # "deepinfra/fp8" -> "_servedbydeepinfra-fp8"
    OPENROUTER_TAG="_servedby${SERVED_BY//\//-}_think${THINKING:-default}"
fi
PROMPT_VERSION="$(python -c 'from src.tasks.base_task import PROMPT_VERSION; print(PROMPT_VERSION)')" \
    || die "could not read PROMPT_VERSION from src/tasks/base_task.py (is the bigobench-eval environment active?)"

# The experiment's folder: the newest data/results/round_2/<date>_<experiment>, else a new one dated today.
RUN_DIR=""
for dir in data/results/round_2/[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]_"$EXPERIMENT"; do
    [ -d "$dir" ] && RUN_DIR="$dir"
done
RUN_DIR="${RUN_DIR:-data/results/round_2/$(date +%Y-%m-%d)_${EXPERIMENT}}"

# "meta-llama/Llama-3.1-70B-Instruct" -> "meta-llama__Llama-3.1-70B-Instruct"
MODEL_DIR="${MODEL//\//__}"

# ===========================================================================
# 3. Running one subtask
# ===========================================================================

run_subtask() {
    local time_or_space="$1"
    local test_set="data/round_2/${TASK}_${time_or_space}_complexity_test_set.jsonl"
    local dump_dir="${RUN_DIR}/${TASK}_complexity_prediction/${MODEL_DIR}/${time_or_space}_${SET_TAG}_${PROMPT_VERSION}${TINY_TAG}_at${AT_K}_temp1${MAX_TOKENS_TAG}${EFFORT_TAG}${OPENROUTER_TAG}"
    local results_file="${dump_dir}/eval_results/${TASK}_complexity_prediction/${time_or_space}${TINY_TAG}_at_${AT_K}-${TASK}_${time_or_space}_complexity_test_set.jsonl"

    [ -f "$test_set" ] || die "missing test set $test_set (see data/README.md)"
    echo "=== ${MODEL} | ${TASK} ${time_or_space} | ${PROVIDER} -> ${dump_dir}"

    # Ask the model and score each answer (result rows in eval_results/)
    python -u src/tasks/eval.py \
        --task "${TASK}_complexity_prediction" \
        --subtask "$time_or_space" \
        --test_set "$test_set" \
        "${MODEL_ARGS[@]}" \
        --dump_dir "$dump_dir"

    run_scores "$time_or_space" "$test_set" "$dump_dir" "$results_file"
}

case "$SUBTASK" in
    both) run_subtask time; run_subtask space ;;
    *) run_subtask "$SUBTASK" ;;
esac
