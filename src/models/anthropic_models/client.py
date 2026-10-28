"""
Client for Claude models through the Anthropic Messages API.

It has the same interface as OpenAIGen (src/models/openai_models/client.py):
src/tasks/eval.py builds one AnthropicGen per run when --provider is
"anthropic"; the runner (src/tasks/runner.py) calls its call_chat() for each
prompt, from several threads at once.

Differences from the OpenAI client, all due to the Messages API:
- System messages go in the `system` parameter, not in `messages`.
- Sampling: no sampling parameter is ever sent, so every model uses its
  default temperature, 1 (the Claude 5 models reject any other value).
- Thinking: with `effort` set, adaptive thinking is turned on
  (thinking={"type": "adaptive"}) and effort sets how much the model thinks;
  this makes models whose thinking is off by default (e.g. Claude Sonnet 4.6)
  comparable with those that always think (the Claude 5 models). Without
  `effort`, thinking is left at the model's default. Models that only support
  extended thinking (e.g. Claude Haiku 4.5, Claude Opus 4.5) reject adaptive
  thinking, so run them without `effort`.
- An answer cut off by max_tokens (thinking included) is logged as TRUNCATED;
  it usually has no text and is scored as a parse error.
- Requests are streamed, so that long answers do not hit the SDK's limit on
  non-streaming requests; only the text blocks of the answer are kept.
- Only transient errors (connection, timeout, rate limit, server overload) are
  retried. Any other API error, e.g. a parameter the model rejects, stops the
  run at once instead of turning every answer into a parse error.
- A request that still fails after every attempt gets no answer (None), so the
  evaluation loop writes no result row for it and the run ends with an error;
  running it again retries only the requests without a row.

The module has two parts:

1. Settings  AnthropicGenArgs (model, max tokens, effort)
             and is_transient_error (which errors are retried).
2. Client    AnthropicGen: sends dialogs to the API, with retries.
"""

import os
from dataclasses import dataclass
from typing import Any, Optional

from anthropic import Anthropic, APIConnectionError, APIStatusError
from tenacity import Retrying, RetryError, retry_if_exception, stop_after_attempt
from tenacity.wait import wait_random_exponential


# ===========================================================================
# 1. Settings
# ===========================================================================

# Values accepted by output_config.effort.
EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")


def is_transient_error(error: BaseException) -> bool:
    """
    Whether a failed request may succeed if sent again: a connection error or
    timeout, a rate limit (429), or a server error or overload (5xx, e.g. 529).
    """
    if isinstance(error, APIConnectionError):
        return True
    return isinstance(error, APIStatusError) and (error.status_code == 429 or error.status_code >= 500)


@dataclass
class AnthropicGenArgs:
    """
    Settings of the Anthropic model client (AnthropicGen).

    Attributes:
        model: model name sent to the API, e.g. "claude-opus-5-5".
        max_tokens: maximum number of generated tokens per answer, thinking included.
        effort: output_config.effort, one of EFFORT_LEVELS, sent together with
            adaptive thinking; None leaves both at the model's default.
    """

    model: str
    max_tokens: int = 16384
    effort: Optional[str] = None


# ===========================================================================
# 2. Client
# ===========================================================================

class AnthropicGen():
    """
    Sends prompts to a Claude model through the Anthropic Messages API and
    returns the answers. call_chat() is safe to call from several threads.

    Attributes:
        client: the Anthropic client.
        args: the client settings.
    """

    def __init__(self, args: AnthropicGenArgs):
        """
        Create the API client.

        Args:
            args: the client settings. The key is read from ANTHROPIC_API_KEY
                (and the endpoint from ANTHROPIC_BASE_URL, if set); the
                timeout is 3600 s.

        Raises:
            ValueError: if args.effort is not one of EFFORT_LEVELS.
        """
        super().__init__()
        if args.effort is not None and args.effort not in EFFORT_LEVELS:
            raise ValueError(f"Unknown effort: {args.effort} (expected one of {', '.join(EFFORT_LEVELS)})")

        print("Using Anthropic API")
        self.client = Anthropic(
            api_key=os.environ.get("ANTHROPIC_API_KEY"),
            max_retries=1,
            # at high effort a model can think for many minutes before the first
            # text arrives; a number of seconds, since recent SDKs are built on
            # httpx2, not httpx
            timeout=3600.0,
        )
        self.args = args

    def call_chat(self, messages: list[dict[str, str]]) -> Optional[str]:
        """
        Send one request and return the text of the answer.

        The messages are converted to the Messages API format: system messages
        are joined into the system prompt, user and assistant messages are
        kept in order, other roles are dropped.

        A transient error (connection, timeout, rate limit, server overload) is
        retried: up to 3 attempts, waiting 30 to 600 s (random exponential
        backoff) between them; the Anthropic client itself also retries once.
        If every attempt fails, None is returned: the request gets no result
        row. Any other API error is raised at once.

        Args:
            messages: chat messages, as [{"role": ..., "content": ...}].

        Returns:
            The text blocks of the answer, joined (thinking blocks are left
            out); empty if the answer has no text, e.g. a refusal; None if
            every attempt failed.

        Raises:
            anthropic.APIStatusError: on a non-transient API error, e.g. a
                parameter the model rejects (400) or a wrong key (401).
        """
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        request: dict[str, Any] = dict(
            model=self.args.model,
            max_tokens=self.args.max_tokens,
            messages=[m for m in messages if m["role"] in ["user", "assistant"]],
        )
        if system:
            request["system"] = system
        if self.args.effort is not None:
            request["output_config"] = {"effort": self.args.effort}
            request["thinking"] = {"type": "adaptive"}

        try:
            for attempt in Retrying(
                wait=wait_random_exponential(min=30, max=600),
                stop=stop_after_attempt(3),
                retry=retry_if_exception(is_transient_error),
            ):
                with attempt:
                    try:
                        with self.client.messages.stream(**request) as stream:
                            response = stream.get_final_message()
                    except Exception as e:
                        print(f"Anthropic API Error {attempt.retry_state.attempt_number}: {e}")
                        raise
                    if response.stop_reason == "max_tokens":
                        print(f"TRUNCATED: the answer reached max_tokens={self.args.max_tokens}")
                    return "".join(block.text for block in response.content if block.type == "text")
        except RetryError:
            print("NO ANSWER: every attempt failed; the request gets no result row")
            return None
