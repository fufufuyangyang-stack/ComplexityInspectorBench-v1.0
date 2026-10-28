# Anthropic client (`src/models/anthropic_models`)

The client through which the tasks query Claude models, through the Anthropic Messages API. It has the same
interface as the OpenAI client in [../openai_models/](../openai_models/), and is used when the run scripts get
`PROVIDER=anthropic` (`--provider anthropic` for `eval.py`).

| Module | Content |
|---|---|
| [client.py](client.py) | `AnthropicGenArgs` (model, effort, concurrency), `is_transient_error`, and `AnthropicGen` (sends the prompts, with retries) |

## Setup

```bash
pip install anthropic            # also installed by create_eval_env.sh
export ANTHROPIC_API_KEY=...
```

`ANTHROPIC_BASE_URL` sends the requests to another endpoint, e.g. a proxy or a test server.

## Running

```bash
PROVIDER=anthropic EFFORT=high MAX_TOKENS=64000 bash run_problem_complexity_prediction.sh claude claude-opus-5-5
PROVIDER=anthropic bash run_problem_complexity_prediction.sh claude claude-haiku-4-5
```

No sampling parameter is ever sent, so every model runs at its default temperature, 1 (the Claude 5 models
reject any other value).

| Setting | Effect |
|---|---|
| `EFFORT` | `output_config.effort`: `low`, `medium`, `high`, `xhigh` or `max`, sent with adaptive thinking (`thinking: {type: adaptive}`); unset leaves both at the model's default (e.g. effort `medium` for Claude Opus 5.5). The folder name ends in `_thinkadaptive_effort<EFFORT>`, or `_effortdefault`. Models without effort or adaptive thinking (Claude Haiku 4.5, Claude Sonnet 4.5, Claude Opus 4.5) reject it: run them without `EFFORT`. |
| `MAX_TOKENS` | `max_tokens`, thinking included (default 16384). At high effort use 64000 or more, so that thinking is not cut off; the folder name then contains `_maxtokens<N>`. |

Result folders are `<time|space>_<cleaned|best>_promptv6[_tiny]_at<k>_temp1[_maxtokens<N>]_thinkadaptive_effort<E>/` (or `..._effortdefault/`), under the model name, inside the experiment folder `data/results/round_2/<date>_<experiment>/`.

## Behaviour

- **Messages.** System messages go in the `system` parameter; user and assistant messages are sent in order,
  and the trailing empty assistant message is dropped (the Claude 5 models reject prefills).
- **Thinking.** With `EFFORT`, adaptive thinking is turned on and effort sets how much the model thinks. This
  makes models whose thinking is off by default (Claude Sonnet 4.6) comparable with the Claude 5 models, which
  always think. Without `EFFORT`, thinking is left at the model's default. `max_tokens` covers thinking and
  answer; an answer cut off by it is logged as `TRUNCATED`. Only the text blocks of the answer are kept and
  scored.
- **Timeout.** One hour per request, since at high effort a model can think for many minutes before the first
  text arrives.
- **Streaming.** Requests are streamed, so that long answers do not hit the SDK's limit on non-streaming
  requests.
- **Failures.** Connection errors, timeouts, rate limits (429) and server errors or overloads (5xx) are retried:
  up to 3 attempts, with random exponential waits of 30 to 600 s. A request that still fails gets no answer
  (`NO ANSWER` in the log): the runner writes no result row for it, and the run ends with an error;
  running the same command again sends only the requests without a row. Any other error,
  e.g. a parameter the model rejects (400) or a wrong key (401), stops the run at once, with the API's message
  in the log (`Anthropic API Error`).
