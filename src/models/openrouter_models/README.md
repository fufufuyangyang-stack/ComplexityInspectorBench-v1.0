# OpenRouter client (`src/models/openrouter_models`)

The client through which the tasks query open-weight models (Llama, Qwen, DeepSeek, ...) through
[OpenRouter](https://openrouter.ai), which serves many open models, each from one or more providers, behind one
OpenAI-compatible API. It has the same interface as the clients in [../openai_models/](../openai_models/) and
[../anthropic_models/](../anthropic_models/), and is used when the run scripts get `PROVIDER=openrouter`
(`--provider openrouter` for `eval.py`).

| Module | Content |
|---|---|
| [client.py](client.py) | `OpenRouterGenArgs` (model, provider, thinking, concurrency), `is_transient_error`, and `OpenRouterGen` (sends the prompts, with retries, and adds up the usage) |

## Setup

```bash
pip install openai               # also installed by create_eval_env.sh
export OPENROUTER_API_KEY=...
```

`OPENROUTER_BASE_URL` sends the requests to another endpoint, e.g. a test server (default
`https://openrouter.ai/api/v1`).

## Running

```bash
PROVIDER=openrouter SERVED_BY=siliconflow/fp8 MAX_TOKENS=32768 \
    bash run_code_complexity_prediction.sh open-models deepseek/deepseek-r1-0528
PROVIDER=openrouter SERVED_BY=siliconflow/fp8 MAX_TOKENS=32768 THINKING=off \
    bash run_code_complexity_prediction.sh open-models qwen/qwen3-32b
```

The model is the OpenRouter model id (`<author>/<model>`). Any OpenRouter model can be run; the models of the
paper are listed in the [main README](../../../README.md#models).

| Setting | Effect |
|---|---|
| `SERVED_BY` | required: the provider every request is pinned to, as an OpenRouter provider slug, e.g. `deepinfra/fp8`. The slug also fixes the precision of the weights. The folder name contains `_servedby<slug>`, with `/` replaced by `-`. |
| `THINKING` | `on` or `off`: `reasoning: {enabled: true|false}`, which turns thinking on or off for hybrid models such as Qwen3. Unset leaves the model's default. The folder name ends in `_thinkon`, `_thinkoff` or `_thinkdefault`. |
| `MAX_TOKENS` | `max_tokens`, reasoning included (default 16384). It must not exceed the provider's output limit, e.g. 11059 for `meta-llama/llama-3.3-70b-instruct` on `novita/bf16`. |

Result folders are `<time|space>_<cleaned|best>_promptv6[_tiny]_at<k>_temp1[_maxtokens<N>]_servedby<S>_think<on|off|default>/`,
under the model name (with `/` replaced by `__`), inside the experiment folder `data/results/round_2/<date>_<experiment>/`.

## Choosing a provider

A model is often served by several providers at different precisions (bf16, fp8, fp4) and prices, so the
provider is part of the setting. Prefer the precision the model was released in (bf16 for Llama and Qwen, fp8 for
DeepSeek V3 and R1). The providers of a model, with their slug (`tag`), precision, prices and limits, are listed
by OpenRouter's public API (no key needed):

```bash
curl -s https://openrouter.ai/api/v1/models/qwen/qwen3-32b/endpoints | python -c '
import json, sys
for e in json.load(sys.stdin)["data"]["endpoints"]:
    p = e["pricing"]
    print(e["tag"], e["quantization"], "in", float(p["prompt"]) * 1e6, "out", float(p["completion"]) * 1e6,
          "context", e["context_length"], "max output", e["max_completion_tokens"])'
```

The model pages on openrouter.ai also show each provider's slug. Providers come and go, so check them before a
run.

## Behaviour

- **Decoding.** Every request sends `temperature: 1` and `top_p: 1`, since open models otherwise run at the
  provider's or the model's own defaults (e.g. temperature 0.6 for Llama 3.1 Instruct).
- **Routing.** `provider: {only: [SERVED_BY], allow_fallbacks: false, require_parameters: true,
  data_collection: "deny"}`: the requests go only to that provider, only if it supports every parameter sent (so
  that `temperature` or `reasoning` is never silently ignored), and only if it does not store or train on
  prompts, so that the test sets do not end up in a provider's data. If the provider does not meet these rules,
  OpenRouter answers 404 and the run stops.
- **Messages.** System, user and assistant messages are sent in order, and the trailing empty assistant message
  is dropped.
- **Reasoning.** Reasoning comes back in its own field and is not scored: only the answer's `content` is. An
  answer cut off by `max_tokens` is logged as `TRUNCATED` and usually scored as a parse error.
- **Timeout.** One hour per request, since a reasoning model can think for many minutes.
- **Failures.** Connection errors, timeouts (408), rate limits (429), server errors (5xx) and errors of the
  upstream provider reported inside a 200 response are retried: up to 3 attempts, with random exponential waits
  of 30 to 600 s. A request that still fails gets no answer (`NO ANSWER` in the log): the runner writes
  no result row for it, and the run ends with an error; running the same command again sends only the requests
  without a row. Any other error, e.g. no matching provider (404), a rejected
  parameter (400), a wrong key (401) or no credits left (402), stops the run at once, with the API's message in
  the log (`OpenRouter API Error`).
- **Usage.** At the end of each task, the log shows which providers served the answers (with a `WARNING` for
  any answer not served by `SERVED_BY`), and the input, output and reasoning tokens and the cost in US dollars,
  as reported by OpenRouter.

OpenRouter passes on the providers' prices without markup, and charges a fee when credits are bought.
