"""
Client for open-weight models through OpenRouter (https://openrouter.ai), which
serves many open models, each from one or more providers, behind one
OpenAI-compatible chat completions API.

It has the same interface as OpenAIGen (src/models/openai_models/client.py):
src/tasks/eval.py builds one OpenRouterGen per run when --provider is
"openrouter"; the runner (src/tasks/runner.py) calls its call_chat() for each
prompt, from several threads at once.

What each request sends:
- temperature 1 and top_p 1, explicitly, since open models otherwise run at the
  provider's or the model's own defaults (e.g. temperature 0.6 for Llama 3.1
  Instruct), while the temperature is fixed at 1 for every model;
- max_tokens, the output limit, reasoning included;
- provider routing: only the provider named by `served_by` (an OpenRouter
  provider slug such as "deepinfra/fp8", which also fixes the precision of the
  weights), with no fallback to other providers, only if it supports every
  parameter sent (require_parameters), and only if it does not store or train
  on prompts (data_collection "deny"), so that the test sets do not end up in a
  provider's data;
- with `thinking`, reasoning={"enabled": true|false}, which turns thinking on
  or off for hybrid models such as Qwen3; without it, the model's default.

Other behaviour:
- Reasoning comes back in its own field (message.reasoning) and is not scored:
  only message.content is the answer.
- An answer cut off by max_tokens (reasoning included) is logged as TRUNCATED;
  it usually has no text and is scored as a parse error.
- Only transient errors (connection, timeout, rate limit, server error, or an
  error of the upstream provider reported inside a 200 response) are retried.
  Any other API error stops the run at once, e.g. a 404 when the pinned
  provider does not serve the model under these routing rules, or a 402 when
  the credits run out.
- A request that still fails after every attempt gets no answer (None), so the
  evaluation loop writes no result row for it and the run ends with an error;
  running it again retries only the requests without a row.
- The provider that served each answer is compared with `served_by`, and the
  token usage and cost are added up; both are printed when the run ends.

The module has two parts:

1. Settings  OpenRouterGenArgs (model, provider, thinking, max tokens)
             and is_transient_error (which errors are retried).
2. Client    OpenRouterGen: sends dialogs to the API, with retries.
"""

import os
import re
import threading
from collections import Counter
from dataclasses import dataclass
from typing import Any, Optional

import httpx
from openai import APIConnectionError, APIStatusError, OpenAI
from tenacity import Retrying, RetryError, retry_if_exception, stop_after_attempt
from tenacity.wait import wait_random_exponential


# ===========================================================================
# 1. Settings
# ===========================================================================

# Decoding settings sent with every request.
TEMPERATURE = 1.0
TOP_P = 1.0

# Values of `thinking`: reasoning turned on or off.
THINKING_VALUES = ("on", "off")

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"


class UpstreamError(Exception):
    """An error of the upstream provider, reported by OpenRouter inside a 200 response."""


def is_transient_error(error: BaseException) -> bool:
    """
    Whether a failed request may succeed if sent again: a connection error or
    timeout, a request timeout (408), a rate limit (429), a server error (5xx),
    or an UpstreamError.
    """
    if isinstance(error, (APIConnectionError, UpstreamError)):
        return True
    return isinstance(error, APIStatusError) and (error.status_code in (408, 429) or error.status_code >= 500)


def _same_provider(served_by: str, name: str) -> bool:
    """
    Whether a provider name returned by OpenRouter (e.g. "DeepInfra") is the
    provider of a slug (e.g. "deepinfra/fp8"), ignoring case and punctuation.
    """
    slug = re.sub(r"[^a-z0-9]", "", served_by.split("/")[0].lower())
    name = re.sub(r"[^a-z0-9]", "", name.lower())
    return slug.startswith(name) or name.startswith(slug)


@dataclass
class OpenRouterGenArgs:
    """
    Settings of the OpenRouter model client (OpenRouterGen).

    Attributes:
        model: OpenRouter model id, e.g. "deepseek/deepseek-r1-0528".
        served_by: OpenRouter provider slug, e.g. "siliconflow/fp8"; the only
            provider the requests may go to.
        thinking: "on" or "off" to turn reasoning on or off; None leaves the
            model's default.
        max_tokens: maximum number of generated tokens per answer, reasoning included.
    """

    model: str
    served_by: str
    thinking: Optional[str] = None
    max_tokens: int = 16384


# ===========================================================================
# 2. Client
# ===========================================================================

class OpenRouterGen():
    """
    Sends prompts to an open model through OpenRouter and returns the answers.
    call_chat() is safe to call from several threads; print_summary() is called
    by eval.py when the run ends.

    Attributes:
        client: the OpenAI client, pointed at OpenRouter.
        args: the client settings.
        served: how many answers each provider served (by the name OpenRouter returns).
        usage: input, output and reasoning tokens, and cost in US dollars, summed over the answers.
    """

    def __init__(self, args: OpenRouterGenArgs):
        """
        Create the API client.

        Args:
            args: the client settings. The key is read from OPENROUTER_API_KEY,
                and the endpoint from OPENROUTER_BASE_URL (default
                https://openrouter.ai/api/v1); the timeout is 3600 s.

        Raises:
            ValueError: if args.served_by is empty or args.thinking is not one of THINKING_VALUES.
        """
        super().__init__()
        if not args.served_by:
            raise ValueError("served_by (the OpenRouter provider slug, e.g. deepinfra/fp8) is required")
        if args.thinking is not None and args.thinking not in THINKING_VALUES:
            raise ValueError(f"Unknown thinking: {args.thinking} (expected one of {', '.join(THINKING_VALUES)})")

        print(f"Using OpenRouter, served by {args.served_by}")
        self.client = OpenAI(
            base_url=os.environ.get("OPENROUTER_BASE_URL", DEFAULT_BASE_URL),
            api_key=os.environ.get("OPENROUTER_API_KEY"),
            max_retries=1,
            # reasoning models can think for many minutes before answering
            timeout=httpx.Timeout(timeout=3600.0, connect=10.0),
        )
        self.args = args
        self.served: Counter = Counter()
        self.usage: Counter = Counter()
        self._lock = threading.Lock()

    def call_chat(self, messages: list[dict[str, str]]) -> Optional[str]:
        """
        Send one request and return the text of the answer.

        A transient error (see is_transient_error) is retried: up to 3
        attempts, waiting 30 to 600 s (random exponential backoff) between
        them; the OpenAI client itself also retries once. If every attempt
        fails, None is returned: the request gets no result row. Any other
        API error is raised at once.

        Args:
            messages: chat messages, as [{"role": ..., "content": ...}].

        Returns:
            The content of the answer (reasoning left out); empty if it has
            none; None if every attempt failed.

        Raises:
            openai.APIStatusError: on a non-transient API error, e.g. no
                endpoint matching the routing rules (404), a rejected
                parameter (400), a wrong key (401) or no credits left (402).
        """
        extra_body: dict[str, Any] = {
            "provider": {
                "only": [self.args.served_by],
                "allow_fallbacks": False,
                "require_parameters": True,
                "data_collection": "deny",
            },
        }
        if self.args.thinking is not None:
            extra_body["reasoning"] = {"enabled": self.args.thinking == "on"}

        try:
            for attempt in Retrying(
                wait=wait_random_exponential(min=30, max=600),
                stop=stop_after_attempt(3),
                retry=retry_if_exception(is_transient_error),
            ):
                with attempt:
                    try:
                        response = self.client.chat.completions.create(
                            model=self.args.model,
                            messages=messages,
                            max_tokens=self.args.max_tokens,
                            temperature=TEMPERATURE,
                            top_p=TOP_P,
                            extra_body=extra_body,
                        )
                        if not response.choices:
                            raise UpstreamError(f"no choices in the response: {getattr(response, 'error', None)}")
                        choice = response.choices[0]
                        if choice.finish_reason == "error":
                            raise UpstreamError(f"upstream error: {getattr(choice, 'error', None)}")
                    except Exception as e:
                        print(f"OpenRouter API Error {attempt.retry_state.attempt_number}: {e}")
                        raise
                    self.record(response)
                    if choice.finish_reason == "length":
                        print(f"TRUNCATED: the answer reached max_tokens={self.args.max_tokens}")
                    return choice.message.content or ""
        except RetryError:
            print("NO ANSWER: every attempt failed; the request gets no result row")
            return None

    def record(self, response: Any) -> None:
        """
        Count the provider that served a response and add up its token usage and cost.

        Args:
            response: a ChatCompletion from OpenRouter, which adds the fields
                `provider` and `usage.cost` to the OpenAI format.
        """
        provider = getattr(response, "provider", None) or "unknown"
        if provider != "unknown" and not _same_provider(self.args.served_by, provider):
            print(f"WARNING: answer served by {provider}, not {self.args.served_by}")
        usage = response.usage
        details = getattr(usage, "completion_tokens_details", None) if usage else None
        with self._lock:
            self.served[provider] += 1
            if usage:
                self.usage["input_tokens"] += usage.prompt_tokens or 0
                self.usage["output_tokens"] += usage.completion_tokens or 0
                self.usage["reasoning_tokens"] += (getattr(details, "reasoning_tokens", None) or 0) if details else 0
                self.usage["cost"] += getattr(usage, "cost", None) or 0

    def print_summary(self) -> None:
        """Print the providers that served the answers, and the token usage and cost."""
        n = sum(self.served.values())
        if n == 0:
            return
        served = ", ".join(f"{name} {count}" for name, count in self.served.most_common())
        u = self.usage
        print(f"OpenRouter: {n} answers, served by {served}")
        print(
            f"OpenRouter usage: {u['input_tokens']} input tokens, {u['output_tokens']} output tokens "
            f"({u['reasoning_tokens']} reasoning, {u['output_tokens'] / n:.0f} per answer), cost ${u['cost']:.4f}"
        )
