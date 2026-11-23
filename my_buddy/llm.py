"""Thin OpenRouter client: one chat-completion call with retries and measurements.

We call the OpenRouter HTTP API directly (OpenAI-compatible format) instead of
using an SDK, so every part of the request/response loop is visible in our code.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from my_buddy import NAME
from my_buddy.config import Settings

RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    """Raised when the model call fails for good (after retries)."""


@dataclass
class ChatResult:
    """One model reply plus the measurements we report to the user."""

    message: dict[str, Any]
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cost_usd: float | None = None
    elapsed_s: float = 0.0  # includes retries and back-off waits
    attempts: int = 1
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def content(self) -> str:
        return self.message.get("content") or ""

    @property
    def tool_calls(self) -> list[dict[str, Any]]:
        return self.message.get("tool_calls") or []


class OpenRouterClient:
    def __init__(self, settings: Settings):
        if not settings.api_key:
            raise LLMError("OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key.")
        self.settings = settings
        self._http = httpx.Client(
            base_url=settings.base_url,
            timeout=settings.request_timeout_s,
            headers={
                "Authorization": f"Bearer {settings.api_key}",
                "X-Title": NAME,  # shows the app name in the OpenRouter dashboard
            },
        )

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
    ) -> ChatResult:
        """Send one chat-completion request. Retries transient errors with back-off."""
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "usage": {"include": True},  # ask OpenRouter to report tokens and cost
        }
        if tools:
            body["tools"] = tools

        start = time.perf_counter()
        last_error = ""
        for attempt in range(1, self.settings.max_retries + 1):
            try:
                resp = self._http.post("/chat/completions", json=body)
            except httpx.HTTPError as exc:
                last_error = f"network error: {exc}"
            else:
                if resp.status_code == 200:
                    data = resp.json()
                    if "error" in data:
                        last_error = f"provider error: {data['error']}"
                    else:
                        return self._to_result(data, model, start, attempt)
                elif resp.status_code in RETRYABLE_STATUS:
                    last_error = f"HTTP {resp.status_code}: {resp.text[:300]}"
                else:
                    # 400/401/402/404...: retrying will not help.
                    raise LLMError(f"HTTP {resp.status_code}: {resp.text[:500]}")
            if attempt < self.settings.max_retries:
                time.sleep(2 ** (attempt - 1))  # 1s, 2s, 4s ...
        raise LLMError(f"model call failed after {self.settings.max_retries} attempts ({last_error})")

    def list_models(self) -> list[dict[str, Any]]:
        """Return OpenRouter's public model list (IDs, prices, supported parameters)."""
        resp = self._http.get("/models")
        resp.raise_for_status()
        return resp.json().get("data", [])

    @staticmethod
    def _to_result(data: dict[str, Any], model: str, start: float, attempt: int) -> ChatResult:
        choices = data.get("choices") or []
        if not choices:
            raise LLMError(f"empty response from model: {str(data)[:300]}")
        usage = data.get("usage") or {}
        return ChatResult(
            message=choices[0].get("message") or {},
            model=data.get("model", model),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            cost_usd=usage.get("cost"),
            elapsed_s=time.perf_counter() - start,
            attempts=attempt,
            raw=data,
        )
