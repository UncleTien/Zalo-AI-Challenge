"""Parsing, validation and normalization for planner intents."""

from __future__ import annotations

import json
import re
from copy import deepcopy
from typing import Any

from src.common.time_utils import parse_relative_time, normalize_datetime


class ParseError(Exception):
    """Planner output is not a JSON object."""


class SchemaError(Exception):
    """A parsed intent was rejected by ``ToolEnv.validate``."""


_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)
_DATETIME_KEYS = {
    "date", "datetime", "date_time", "time", "timestamp", "remind_at",
    "due_at", "start_at", "end_at", "scheduled_at", "starts_at", "ends_at",
}
_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class SchemaValidator:
    """Keep JSON parsing and ToolEnv validation separate from the planner."""

    def parse_intent(self, raw_text: str) -> dict[str, Any]:
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise ParseError("planner output is empty")
        text = raw_text.strip()
        if text.startswith(("Goal check: ", "Invalid goal: ", "Invalid action: ")) and "\n" not in text:
            raise ParseError(text)
        fenced = _FENCE_RE.search(text)
        candidates = [fenced.group(1).strip()] if fenced else []
        candidates.append(text)
        for candidate in candidates:
            try:
                value = json.loads(candidate)
            except json.JSONDecodeError:
                # Permit short prose around a JSON object, while still using
                # the standard decoder and never evaluating model output.
                decoder = json.JSONDecoder()
                for index, char in enumerate(candidate):
                    if char != "{":
                        continue
                    try:
                        value, _ = decoder.raw_decode(candidate[index:])
                        break
                    except json.JSONDecodeError:
                        value = None
                else:
                    value = None
            if isinstance(value, dict):
                return value
        raise ParseError("no valid JSON object found in planner output")

    def validate_call(self, env: Any, intent: dict[str, Any]) -> tuple[bool, str | None]:
        if not isinstance(intent, dict):
            raise SchemaError("intent must be an object")
        name = intent.get("tool") or intent.get("name")
        arguments = intent.get("arguments", {})
        if not isinstance(name, str) or not name:
            raise SchemaError("intent.tool/name must be a non-empty string")
        if not isinstance(arguments, dict):
            raise SchemaError("intent.arguments must be an object")
        result = env.validate(name, arguments)
        if not isinstance(result, dict):
            raise SchemaError("env.validate returned a non-object")
        if bool(result.get("ok")):
            return True, None
        message = result.get("error") or result.get("message") or "tool arguments rejected"
        return False, str(message)

    def normalize_arguments(
        self, arguments: dict[str, Any], current_time: str, timezone: str
    ) -> dict[str, Any]:
        if not isinstance(arguments, dict):
            raise SchemaError("arguments must be an object")

        def visit(value: Any, key: str | None = None) -> Any:
            if isinstance(value, dict):
                return {name: visit(child, name) for name, child in value.items()}
            if isinstance(value, list):
                return [visit(child, key) for child in value]
            if not isinstance(value, str):
                return value
            if (key or "").casefold() in _DATETIME_KEYS:
                relative = parse_relative_time(value, current_time, timezone)
                if relative is not None:
                    return relative
                if (key or "").casefold() == "date" and _DATE_ONLY_RE.fullmatch(value):
                    return value
                try:
                    return normalize_datetime(value)
                except ValueError:
                    return value
            return value

        return deepcopy(visit(arguments))

    def classify_error(self, error: Exception) -> str:
        if isinstance(error, ParseError):
            return "parse_error"
        if isinstance(error, SchemaError):
            return "schema_error"
        return "schema_error"

