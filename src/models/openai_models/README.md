# OpenAI client (`src/models/openai_models`)

The client through which the tasks query OpenAI models, through the OpenAI chat completions API. It is used when
the run scripts get `PROVIDER=openai` (the default; `--provider openai` for `eval.py`), and has the same interface
as the Anthropic and OpenRouter clients in [../anthropic_models/](../anthropic_models/) and
[../openrouter_models/](../openrouter_models/).

| Module | Content |
|---|---|
| [client.py](client.py) | `OpenAIGenArgs` (model, max tokens), `is_transient_error`, and `OpenAIGen` (sends the prompts, with retries) |

[../../tasks/eval.py](../../tasks/eval.py) builds one `OpenAIGen` per run from its command-line arguments; the
runner ([../../tasks/runner.py](../../tasks/runner.py)) calls `OpenAIGen.call_chat` for each prompt, from
`--concurrency` threads at once.

## Setup

```bash
pip install openai               # also installed by create_eval_env.sh
export OPENAI_API_KEY=...
```

`OPENAI_BASE_URL` sends the requests to another endpoint, e.g. a test server.

## Running

```bash
bash run_code_complexity_prediction.sh openai gpt-5-mini
```

| Setting | Effect |
|---|---|
| `MAX_TOKENS` | `max_completion_tokens`, reasoning included (default 16384); the folder name then contains `_maxtokens<N>`. |

## Behaviour

- **Messages.** System, user and assistant messages are sent in order, and the trailing empty assistant message
  is dropped.
- **Decoding.** No sampling parameter is sent, so every model runs at its default temperature, 1. Requests send
  `max_completion_tokens`, which every OpenAI chat model accepts and reasoning models (o-series, gpt-5*) require,
  so they need no special setting. Reasoning is not returned; only the content of the answer is scored. An answer
  cut off by `max_completion_tokens` is logged as `TRUNCATED`.
- **Timeout.** 600 s per request, since reasoning models can think for minutes before answering.
- **Failures.** Connection errors, timeouts, request timeouts (408), rate limits (429) and server errors (5xx) are
  retried: up to 3 attempts, with random exponential waits of 30 to 600 s. A request that still fails gets no
  answer (`NO ANSWER` in the log): the runner writes no result row for it, and the run ends with an
  error; running the same command again sends only the requests without a row. Any other error, e.g. an unknown
  model (404), a parameter the model rejects (400) or a wrong key (401), stops the run at once, with the API's
  message in the log (`OpenAI API Error`).
