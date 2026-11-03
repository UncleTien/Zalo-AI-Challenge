"""Strict adapter around the competition's ToolEnv contract."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any


class ToolEnvAdapter:
    """Expose only the tools installed for the current sample.

    The adapter intentionally delegates state, call logging and state hashing
    to the supplied environment. It never opens environment files or derives
    a hash from a copied state.
    """

    MISSING_INFO_TOOL = "sys.ask_missing_info"

    def __init__(
        self,
        env: Any,
        installed_apps: Mapping[str, Any] | None = None,
        max_observation_chars: int = 2000,
    ) -> None:
        if max_observation_chars <= 0:
            raise ValueError("max_observation_chars must be positive")
        self.env = env
        self.max_observation_chars = max_observation_chars
        self.allowed_tools = self._collect_tools(installed_apps or {})
        self.allowed_tools.add(self.MISSING_INFO_TOOL)

    @staticmethod
    def _collect_tools(installed_apps: Mapping[str, Any]) -> set[str]:
        tools: set[str] = set()
        for app_name, app in installed_apps.items():
            if isinstance(app, Mapping):
                values = app.get("tools", [])
            else:
                values = app if isinstance(app, (list, tuple, set)) else []
            for value in values:
                if isinstance(value, str) and value:
                    tools.add(value)
        return tools

    def _guard(self, name: str) -> dict[str, Any] | None:
        if not isinstance(name, str) or name not in self.allowed_tools:
            return {"ok": False, "error": f"tool not installed: {name!r}"}
        return None

    def validate(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Validate without creating a ToolEnv call-log side effect."""

        denied = self._guard(name)
        if denied is not None:
            return denied
        if not isinstance(arguments, dict):
            return {"ok": False, "error": "arguments must be an object"}
        try:
            result = self.env.validate(name, arguments)
        except Exception as exc:
            return {"ok": False, "error": f"validation exception: {exc}"}
        return result if isinstance(result, dict) else {"ok": False, "error": "invalid validation result"}

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Execute one allowed call and return a size-bounded observation."""

        denied = self._guard(name)
        if denied is not None:
            return denied
        if not isinstance(arguments, dict):
            return {"ok": False, "error": "arguments must be an object"}
        try:
            result = self.env.call(name, arguments)
        except Exception as exc:
            return {"ok": False, "error": f"tool exception: {exc}"}
        if not isinstance(result, dict):
            return {"ok": False, "error": "invalid tool result"}
        return self._bounded_result(result)

    def _bounded_result(self, result: dict[str, Any]) -> dict[str, Any]:
        encoded = json.dumps(result, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        if len(encoded) <= self.max_observation_chars:
            return result
        return {
            "ok": bool(result.get("ok", False)),
            "truncated": True,
            "observation": encoded[: max(0, self.max_observation_chars - 16)] + "...[truncated]",
        }

    def get_tool_calls(self) -> list[dict[str, Any]]:
        return self.env.get_tool_calls()

    def get_state_hash(self) -> str:
        return self.env.get_state_hash()

