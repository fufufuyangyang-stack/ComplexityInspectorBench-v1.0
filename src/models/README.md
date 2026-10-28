# Models (`src/models`)

Code for running inference with different models, so that the tasks in [../tasks/](../tasks/) can query them.

| Folder | Content |
|---|---|
| [openai_models/](openai_models/) | `OpenAIGen`: the client that sends the prompts to an OpenAI model through the OpenAI API ([README](openai_models/README.md)) |
| [anthropic_models/](anthropic_models/) | `AnthropicGen`: the client that sends the prompts to a Claude model through the Anthropic Messages API ([README](anthropic_models/README.md)) |
| [openrouter_models/](openrouter_models/) | `OpenRouterGen`: the client that sends the prompts to an open-weight model through OpenRouter, pinned to one provider ([README](openrouter_models/README.md)) |

The run scripts choose the client with `PROVIDER`:

- `openai` (the default): the OpenAI Python client (`OpenAIGen` in
  [openai_models/client.py](openai_models/client.py)), reaching the OpenAI API (with `OPENAI_API_KEY`).
- `anthropic`: the Anthropic Python client (`AnthropicGen` in
  [anthropic_models/client.py](anthropic_models/client.py)), reaching the Anthropic API (with
  `ANTHROPIC_API_KEY`).
- `openrouter`: the OpenAI Python client pointed at OpenRouter (`OpenRouterGen` in
  [openrouter_models/client.py](openrouter_models/client.py), with `OPENROUTER_API_KEY`), for open-weight
  models, each pinned to the provider given with `SERVED_BY`.

All clients have the same interface: `call_chat(messages)` returns the model's answer, or `None` if every attempt
failed; the runner ([../tasks/runner.py](../tasks/runner.py)) calls it from several threads at once. Code for other
providers or local runners belongs here.
