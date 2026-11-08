"""Build bounded planner messages from sample context and tool catalog."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from src.agent.prompts import build_system_prompt, count_tokens_approx
from src.agent.retrieval import _tokens
from src.common.config import Config
from src.common.time_utils import parse_relative_time


LOGGER = logging.getLogger(__name__)
_RELATIVE_RE = re.compile(
    r"(?<!\w)(?:ngày kia|ngay kia|tối nay|toi nay|tuần tới|tuan toi|tuần sau|tuan sau|"
    r"sau\s+\d+\s*(?:tiếng|giờ)|nửa\s+tiếng(?:\s+nữa)?|"
    r"(?:\d{1,2}|[a-zà-ỹ]+(?:\s+[a-zà-ỹ]+)?)\s+rưỡi(?:\s+(?:sáng|trưa|chiều|tối))?|"
    r"(?:\d{1,2}|[a-zà-ỹ]+(?:\s+[a-zà-ỹ]+)?)\s+giờ\s+(?:sáng|trưa|chiều|tối)|"
    r"hôm nay|hom nay|mai)(?!\w)",
    re.IGNORECASE,
)
_SCHEMA_KEYS = frozenset({"description", "required", "enum", "type", "x-ref", "x-one-of", "x-match"})
_ROUTING_STOP_WORDS = {"minh", "toi", "ban", "giup", "cho", "cai", "mot", "nhe", "nay", "do"}


def rank_tools(transcript: str, tools: list[dict], examples: list[dict]) -> list[str]:
    query = _tokens(transcript) - _ROUTING_STOP_WORDS
    hints = {
        call["name"] for example in examples for call in example.get("tool_calls", [])
        if isinstance(call, dict) and isinstance(call.get("name"), str)
    }
    ranked = []
    for tool in tools:
        name = tool["name"]
        description = _tokens(name + " " + tool.get("description", ""))
        score = len(query & description) + (2 if name in hints else 0)
        if score >= 2:
            ranked.append((-score, name))
    return [name for _, name in sorted(ranked)[:8]]


def _reduced_schema(value: Any) -> Any:
    if isinstance(value, list):
        return [_reduced_schema(item) for item in value]
    if not isinstance(value, dict):
        return value
    reduced: dict[str, Any] = {}
    for key, child in value.items():
        if key in _SCHEMA_KEYS:
            reduced[key] = _reduced_schema(child)
        elif key == "properties" and isinstance(child, dict):
            reduced[key] = {name: _reduced_schema(schema) for name, schema in child.items()}
    return reduced


def _compact_tool(tool: dict) -> dict:
    """Keep names and validation constraints; omit verbose prose from the hot path."""
    def compact(value: Any) -> Any:
        if isinstance(value, list):
            return [compact(item) for item in value]
        if isinstance(value, dict):
            return {key: compact(item) for key, item in value.items() if key != "description"}
        return value

    return {
        "name": tool["name"],
        "kind": tool.get("kind"),
        "description": tool.get("description", "").split(";", 1)[0][:96],
        "parameters": compact(tool["parameters"]),
    }


class ContextBuilder:
    """Construct planner messages while enforcing the 16K token budget."""

    def __init__(self, cfg: Config, catalog: dict | None = None, logger: logging.Logger | None = None, retriever: Any | None = None) -> None:
        self.cfg = cfg
        self.logger = logger or LOGGER
        self.catalog = catalog if catalog is not None else self._load_catalog()
        self.retriever = retriever

    def _load_catalog(self) -> dict:
        path = self.cfg.root / self.cfg.split / f"{self.cfg.split}_tools_catalog.json"
        if not path.is_file():
            self.logger.warning("Tool catalog not found: %s", path)
            return {"apps": []}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            self.logger.error("Unable to load tool catalog path=%s error=%s", path, exc)
            return {"apps": []}

    def build_tool_schemas(self, installed_apps: dict, catalog: dict) -> list[dict]:
        """Return reduced schemas only for tools installed in this sample."""

        installed_names = {
            tool_name
            for app in (installed_apps or {}).values()
            if isinstance(app, dict)
            for tool_name in (app.get("tools") or [])
        }
        catalog_tools: dict[str, dict] = {}
        for app in (catalog or {}).get("apps", []) or []:
            for tool in app.get("tools", []) or []:
                if isinstance(tool, dict) and isinstance(tool.get("name"), str):
                    catalog_tools[tool["name"]] = tool

        schemas: list[dict] = []
        for name in sorted(installed_names):
            tool = catalog_tools.get(name)
            if tool is None:
                self.logger.warning("Installed tool missing from catalog: %s", name)
                continue
            schema = {
                "name": name,
                "kind": tool.get("kind"),
                "description": tool.get("description", ""),
                "parameters": _reduced_schema(tool.get("parameters", {})),
                "returns": tool.get("returns"),
            }
            schemas.append({key: value for key, value in schema.items() if value is not None})
        return schemas

    def resolve_relative_time(self, text: str, current_time: str, timezone: str) -> str:
        """Replace recognized Vietnamese relative-time phrases with ISO-8601."""

        if not isinstance(text, str):
            return text

        def replace(match: re.Match[str]) -> str:
            value = parse_relative_time(match.group(0), current_time, timezone)
            return value if value is not None else match.group(0)

        return _RELATIVE_RE.sub(replace, text)

    @staticmethod
    def _history_message(turn: dict, current_time: str, timezone: str) -> dict:
        role = turn.get("role", "user")
        content = turn.get("content", "")
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False, sort_keys=True)
        if role == "user":
            return {"role": "user", "content": content}
        extras: list[str] = [content]
        if turn.get("tool_calls"):
            extras.append("[tool_calls] " + json.dumps(turn["tool_calls"], ensure_ascii=False, sort_keys=True))
        if turn.get("tool_results"):
            extras.append("[tool_results] " + json.dumps(turn["tool_results"], ensure_ascii=False, sort_keys=True))
        return {"role": "assistant", "content": "\n".join(part for part in extras if part)}

    @staticmethod
    def _serialized_size(messages: list[dict]) -> int:
        return count_tokens_approx(json.dumps(messages, ensure_ascii=False, sort_keys=True))

    def _fit_budget(self, messages: list[dict]) -> list[dict]:
        input_budget = max(0, self.cfg.MAX_CONTEXT_TOKENS - self.cfg.MAX_NEW_TOKENS)
        while len(messages) > 2 and self._serialized_size(messages) > input_budget:
            # Keep system and current user request; drop oldest history first.
            messages.pop(1)
        if self._serialized_size(messages) <= input_budget:
            return messages

        # A pathological system prompt/current transcript can still exceed the
        # budget. Preserve valid message structure and truncate content.
        allowed_chars = max(0, int(input_budget * 3.5))
        system_content = messages[0].get("content", "")
        current_content = messages[-1].get("content", "")
        if len(system_content) + len(current_content) > allowed_chars:
            self.logger.warning("Context exceeds token budget after history trimming; truncating current/system content")
            system_limit = min(len(system_content), max(0, allowed_chars // 2))
            messages[0]["content"] = system_content[:system_limit]
            remaining = max(0, allowed_chars - system_limit)
            messages[-1]["content"] = current_content[:remaining]
        return messages

    def build_messages(self, item: dict, transcript: str, transcript_history: list[dict]) -> list[dict]:
        """Build system/history/current-user chat messages within token budget."""

        context = item.get("context") or {}
        current_time = context.get("current_time", "")
        timezone = context.get("timezone", self.cfg.timezone)
        user_profile = dict(context.get("user_profile") or {})
        if context.get("location") is not None:
            user_profile["location"] = context["location"]
        tools = self.build_tool_schemas(context.get("installed_apps") or {}, self.catalog)
        reference_examples = self.retriever.retrieve(transcript) if self.retriever is not None else []
        system = build_system_prompt(
            [_compact_tool(tool) for tool in tools] if self.cfg.COMPACT_TOOL_PROMPT else tools,
            current_time, timezone, user_profile,
            react_mode=self.cfg.ENABLE_REACT,
            reference_examples=reference_examples,
        )
        shortlist = rank_tools(transcript, tools, reference_examples) if self.cfg.ENABLE_TOOL_ROUTER else []
        if shortlist:
            system += (
                "\nGợi ý tool cho bước đầu (kiểm tra lại với yêu cầu mới nhất): "
                + ", ".join(shortlist)
                + ". Nếu không phù hợp, dùng danh sách tool đầy đủ ở trên."
            )
        messages: list[dict] = [{"role": "system", "content": system}]
        for turn in transcript_history or []:
            messages.append(self._history_message(turn, current_time, timezone))
        current = self.resolve_relative_time(transcript or "", current_time, timezone)
        messages.append({"role": "user", "content": "[YÊU CẦU HIỆN TẠI]\n" + current})
        return self._fit_budget(messages)
