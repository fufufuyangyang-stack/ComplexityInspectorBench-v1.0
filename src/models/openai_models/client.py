"""
Client for OpenAI models through the OpenAI chat completions API.

src/tasks/eval.py builds one OpenAIGen per run when --provider is "openai" (the
default); the runner (src/tasks/runner.py) calls its call_chat() for each prompt,
from several threads at once. The Anthropic and OpenRouter clients
(src/models/anthropic_models/, src/models/openrouter_models/) have the same interface.

What each request sends:
- the system, user and assistant messages of the dialog, in order;
- max_completion_tokens, the output limit, reasoning included, which every
  OpenAI chat model accepts and reasoning models (o-series, gpt-5*) require;
- no sampling parameter, so every model uses its default temperature, 1.

Other behaviour:
- Reasoning is not returned by the chat completions API: only message.content
  is the answer.
- An answer cut off by max_completion_tokens (reasoning included) is logged as
  TRUNCATED; it usually has no text and is scored as a parse error.
- Only transient errors (connection, timeout, rate limit, server error) are
  retried. Any other API error, e.g. an unknown model (404) or a parameter the
  model rejects (400), stops the run at once.
- A request that still fails after every attempt gets no answer (None), so the
  evaluation loop writes no result row for it and the run ends with an error;
  running it again retries only the requests without a row.

The module has two parts:

1. Settings  OpenAIGenArgs (model, max tokens)
             and is_transient_error (which errors are retried).
2. Client    OpenAIGen: sends dialogs to the API, with retries.
"""

import os
from dataclasses import dataclass
from typing import Optional

import httpx
from openai import APIConnectionError, APIStatusError, OpenAI
from tenacity import Retrying, RetryError, retry_if_exception, stop_after_attempt
from tenacity.wait import wait_random_exponential


# ===========================================================================
# 1. Settings
# ===========================================================================

def is_transient_error(error: BaseException) -> bool:
    """
    Whether a failed request may succeed if sent again: a connection error or
    timeout, a request timeout (408), a rate limit (429), or a server error (5xx).
    """
    if isinstance(error, APIConnectionError):
        return True
    return isinstance(error, APIStatusError) and (error.status_code in (408, 429) or error.status_code >= 500)


@dataclass
class OpenAIGenArgs:
    """
    Settings of the OpenAI model client (OpenAIGen).

    Attributes:
        model: model name sent to the API, e.g. "gpt-5-mini".
        max_tokens: maximum number of generated tokens per answer, reasoning
            included (sent as max_completion_tokens).
    """

    model: str
    max_tokens: int = 16384


# ===========================================================================
# 2. Client
# ===========================================================================

class OpenAIGen():
    """
    Sends prompts to an OpenAI model through the chat completions API and
    returns the answers. call_chat() is safe to call from several threads.

    Attributes:
        client: the OpenAI client.
        args: the client settings.
    """

    def __init__(self, args: OpenAIGenArgs):
        """
        Create the API client.

        Args:
            args: the client settings. The key is read from OPENAI_API_KEY (and
                the endpoint from OPENAI_BASE_URL, if set); the timeout is 600 s.
        """
        super().__init__()
        print("Using OpenAI API")
        self.client = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY"),
            max_retries=1,
            # reasoning models (o-series, gpt-5) can think for minutes before answering
            timeout=httpx.Timeout(timeout=600.0, connect=5.0),
        )
        self.args = args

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
            The content of the answer; empty if it has none (e.g. cut off
            while reasoning); None if every attempt failed.

        Raises:
            openai.APIStatusError: on a non-transient API error, e.g. an
                unknown model (404), a rejected parameter (400) or a wrong
                key (401).
        """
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
                            max_completion_tokens=self.args.max_tokens,
                        )
                    except Exception as e:
                        print(f"OpenAI API Error {attempt.retry_state.attempt_number}: {e}")
                        raise
                    choice = response.choices[0]
                    if choice.finish_reason == "length":
                        print(f"TRUNCATED: the answer reached max_tokens={self.args.max_tokens}")
                    return choice.message.content or ""
        except RetryError:
            print("NO ANSWER: every attempt failed; the request gets no result row")
            return None
