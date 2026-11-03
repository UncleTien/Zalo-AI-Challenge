"""OpenAI API planner adapter for the APIs track.

This adapter implements the same ``next_action`` interface as ``QwenPlanner``
without changing the offline/local-model path used by the SLM and LLM tracks.
The API key is read from ``OPENAI_API_KEY`` and is never included in logs.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any


class OpenAIPlanner:
    """Call an OpenAI chat model and return the planner's raw JSON text."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        endpoint: str = "https://api.openai.com/v1/chat/completions",
        timeout_sec: float = 30.0,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is not set")
        if timeout_sec <= 0:
            raise ValueError("timeout_sec must be positive")
        self.endpoint = endpoint
        self.timeout_sec = timeout_sec

    def next_action(self, messages: list[dict[str, Any]], max_new_tokens: int = 512) -> str:
        """Generate one planner action, preserving the existing AgentLoop contract."""

        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_new_tokens,
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_sec) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"OpenAI API HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"OpenAI API request failed: {exc}") from exc

        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("OpenAI API response missing choices[0].message.content") from exc
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("OpenAI API returned empty planner content")
        return content.strip()
