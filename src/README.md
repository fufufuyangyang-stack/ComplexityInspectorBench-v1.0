# Source code (`src`)

| Folder | Content |
|---|---|
| [complexity/](complexity/) | `complexity_classes.py`: the grammar of answers, the parser, the fragment F of supported expressions, the normalization, the comparison, and the registry of complexity classes with their order ([README](complexity/README.md)) |
| [tasks/](tasks/) | the two tasks, the evaluation harness and the scoring ([README](tasks/README.md)) |
| [models/](models/) | code for running inference with different models; `models/openai_models/`, `models/anthropic_models/` and `models/openrouter_models/` are the clients that query them ([README](models/README.md)) |

The run scripts, in the parent folder, call `tasks/eval.py` and then the scoring in `tasks/metrics/`. To
evaluate an OpenAI model, only `tasks/` and `models/openai_models/` are needed (`models/anthropic_models/` for a
Claude model, `models/openrouter_models/` for an open-weight model).

Every module has a docstring describing its parts, and every class and function a docstring. The scripts put
the project root on `sys.path` themselves, so they can be run directly from it.
