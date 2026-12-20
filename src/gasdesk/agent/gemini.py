"""The agent's model: Google Gemini through the `google-genai` SDK (free AI Studio tier).

Free-tier keys are rate limited per minute, so requests that get 429 or 5xx are retried with
exponential backoff by the SDK. Tests never construct this class; they use a scripted model.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any, Final

from google import genai
from google.genai import types

DEFAULT_MODEL: Final = "gemini-3.8-flash"
RETRY: Final = types.HttpRetryOptions(attempts=5, initial_delay=2.0, max_delay=60.0)


class GeminiError(RuntimeError):
    """The model returned no usable reply (blocked, empty, or out of retries)."""


def first_line(text: str, limit: int = 200) -> str:
    """The first sentence of an API message on one line: Google's 429 text runs to many lines."""
    flat = re.sub(r"\s+", " ", text).strip()
    sentence = re.split(r"(?<=[.!?]) ", flat, maxsplit=1)[0]
    return sentence if len(sentence) <= limit else sentence[: limit - 3] + "..."


def describe_api_error(code: int | None, message: str | None, details: Any = None) -> str:
    """A one-line, readable message for a Gemini API error."""
    said = first_line(message or "")
    if code == 429:
        if "PerDay" in f"{message} {details}":
            return (
                "Gemini free-tier daily quota used up (429). The free tier allows a fixed "
                "number of requests per model per day, and each question takes several. "
                "It resets at midnight Pacific time (09:00 CET); try again then, or set "
                f"GASDESK_GEMINI_MODEL to another model. Google said: {said}"
            )
        return (
            "Gemini free-tier rate limit hit (429), still failing after retries. The free tier "
            "caps requests per minute and per day for each model; the daily cap resets at "
            "midnight Pacific time (09:00 CET). Wait a minute and try again, or set "
            f"GASDESK_GEMINI_MODEL to another model. Google said: {said}"
        )
    return f"Gemini API error {code}: {said}"


class GeminiModel:
    def __init__(self, api_key: str, model: str = DEFAULT_MODEL) -> None:
        self.model = model
        self._client = genai.Client(
            api_key=api_key, http_options=types.HttpOptions(retry_options=RETRY)
        )

    async def generate(
        self, contents: Sequence[types.Content], config: types.GenerateContentConfig
    ) -> types.Content:
        config = config.model_copy(
            update={
                # Tools are declarations only; the agent loop runs them itself.
                "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True)
            }
        )
        try:
            response = await self._client.aio.models.generate_content(
                model=self.model, contents=list(contents), config=config
            )
        except genai.errors.APIError as exc:
            raise GeminiError(describe_api_error(exc.code, exc.message, exc.details)) from exc
        if not response.candidates or response.candidates[0].content is None:
            reason = response.prompt_feedback.block_reason if response.prompt_feedback else None
            raise GeminiError(f"Gemini returned no reply (block reason: {reason})")
        # Return the content as sent, so Gemini 3 thought signatures go back on the next turn.
        return response.candidates[0].content
