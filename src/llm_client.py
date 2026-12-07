"""LLM client with OpenAI and Ollama backends; structured JSON + retry."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any, TypeVar

from .models import _Model

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=_Model)

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```")
_DECODER = json.JSONDecoder()
_client: Any = None


def _get_client():
    """Lazily create an OpenAI-compatible client (Ollama if OLLAMA_BASE_URL set)."""
    global _client
    if _client is not None:
        return _client
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    from openai import OpenAI

    base = os.getenv("OLLAMA_BASE_URL", "").strip()
    if base:
        _client = OpenAI(base_url=base, api_key=os.getenv("OLLAMA_API_KEY", "ollama"), timeout=120.0)
    else:
        _client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), timeout=60.0)
    return _client


def _extract_json(raw: str) -> str:
    """Extract a JSON object from model output (handles markdown fences and surrounding prose)."""
    s = raw.strip()
    if not s:
        return s
    # Fast path: already starts with '{' and ends with '}'
    if s[0] == "{" and s[-1] == "}":
        try:
            json.loads(s)
            return s
        except json.JSONDecodeError:
            pass
    # Fenced ```json ... ``` block
    if "```" in s:
        m = _FENCED_JSON_RE.search(s)
        if m:
            candidate = m.group(1).strip()
            try:
                json.loads(candidate)
                return candidate
            except json.JSONDecodeError:
                pass
    # Balanced object scan via JSONDecoder.raw_decode
    idx = s.find("{")
    while idx != -1:
        try:
            _, end = _DECODER.raw_decode(s, idx)
            return s[idx:end]
        except json.JSONDecodeError:
            idx = s.find("{", idx + 1)
    return s


def _with_retry(fn, retry_types: tuple[type[BaseException], ...]):
    """Execute fn with exponential backoff (uses tenacity if available)."""
    try:
        from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential
        wrapped = retry(
            retry=retry_if_exception_type(retry_types),
            stop=stop_after_attempt(4),
            wait=wait_exponential(multiplier=2, min=2, max=30),
            reraise=True,
        )(fn)
        return wrapped()
    except ImportError:
        return fn()


class LLMClient:
    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.0, max_tokens: int = 2048):
        self.model_name = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.total_tokens_used: int = 0
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0
        self.call_count: int = 0
        self._is_ollama = bool(os.getenv("OLLAMA_BASE_URL", "").strip())

    def _complete(self, messages: list[dict[str, str]], *, json_mode: bool = False) -> str:
        start = time.time()
        kw: dict[str, Any] = {
            "model": self.model_name,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": messages,
        }
        if json_mode and not self._is_ollama:
            kw["response_format"] = {"type": "json_object"}
        response = _get_client().chat.completions.create(**kw)
        self._track(response, time.time() - start)
        return response.choices[0].message.content or ""

    def call(self, system_prompt: str, user_prompt: str, response_model: type[T]) -> T:
        """Call LLM and parse response into a model."""
        from openai import APIConnectionError, APITimeoutError, RateLimitError

        messages = [
            {"role": "system", "content": system_prompt + "\nRespond with valid JSON only. No other text."},
            {"role": "user", "content": user_prompt},
        ]

        def _once() -> T:
            raw = self._complete(messages, json_mode=True)
            if self._is_ollama:
                raw = _extract_json(raw)
            return response_model.model_validate_json(raw)

        return _with_retry(_once, (ValueError, json.JSONDecodeError, APITimeoutError, APIConnectionError, RateLimitError))

    def call_raw(self, system_prompt: str, user_prompt: str) -> str:
        """Call LLM and return raw text."""
        from openai import APIConnectionError, APITimeoutError, RateLimitError

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        return _with_retry(
            lambda: self._complete(messages, json_mode=False),
            (APITimeoutError, APIConnectionError, RateLimitError),
        )

    def _track(self, response: Any, elapsed: float) -> None:
        if getattr(response, "usage", None):
            self.total_tokens_used += response.usage.total_tokens or 0
            self.total_prompt_tokens += response.usage.prompt_tokens or 0
            self.total_completion_tokens += response.usage.completion_tokens or 0
        self.call_count += 1
        logger.debug("LLM call #%d  %.2fs", self.call_count, elapsed)

    def reset_tracking(self) -> None:
        self.total_tokens_used = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.call_count = 0

    @property
    def usage_summary(self) -> dict[str, int]:
        return {
            "total_tokens": self.total_tokens_used,
            "prompt_tokens": self.total_prompt_tokens,
            "completion_tokens": self.total_completion_tokens,
            "api_calls": self.call_count,
        }
