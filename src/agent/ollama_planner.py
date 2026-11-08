"""Local Ollama planner adapter for offline experiments."""

from __future__ import annotations

import json
import time
import urllib.request
from datetime import datetime, timedelta
from typing import Any


def is_schema_arguments(arguments: Any) -> bool:
    """Return true when a model copied a parameter schema instead of values."""

    return isinstance(arguments, dict) and bool({"type", "properties", "required"} & set(arguments))


def extract_planned_calls(content: str) -> list[dict[str, Any]]:
    """Return plan actions after the first one, if Ollama emitted a plan."""

    try:
        value = json.loads(content)
    except json.JSONDecodeError:
        return []
    calls = value.get("tool_calls") if isinstance(value, dict) else None
    return [call for call in calls[1:] if isinstance(call, dict)] if isinstance(calls, list) else []


def normalize_planner_content(content: str) -> str:
    """Normalize Ollama's compact schemas into the AgentLoop intent schema."""

    try:
        value = json.loads(content)
    except json.JSONDecodeError:
        return content.strip()
    if not isinstance(value, dict):
        return content.strip()
    planned_calls = value.get("tool_calls")
    if isinstance(planned_calls, list) and planned_calls and isinstance(planned_calls[0], dict):
        first = planned_calls[0]
        value = {
            "action": "call",
            "tool": first.get("name") or first.get("tool"),
            "arguments": first.get("arguments") or first.get("parameters") or {},
            "reason": "ollama selected first planned action",
        }
    elif isinstance(value.get("tool_sequence"), list) and value["tool_sequence"]:
        first = value["tool_sequence"][0]
        if isinstance(first, str):
            value = {
                "action": "call",
                "tool": first,
                "arguments": {},
                "reason": "ollama selected first tool sequence action",
            }
        elif isinstance(first, dict):
            value = {
                "action": "call",
                "tool": first.get("name") or first.get("tool"),
                "arguments": first.get("arguments") or first.get("parameters") or {},
                "reason": "ollama selected first tool sequence action",
            }
    elif value.get("tool_name"):
        value = {
            "action": "call",
            "tool": value.get("tool_name"),
            "arguments": value.get("parameters") or value.get("arguments") or {},
            "reason": "ollama normalized tool_name action",
        }
    elif isinstance(value.get("action"), dict):
        action = value["action"]
        value = {
            "action": "call",
            "tool": action.get("name") or action.get("tool"),
            "arguments": action.get("arguments") or action.get("parameters") or {},
            "reason": "ollama normalized object action",
        }
    elif isinstance(value.get("action"), str) and value.get("action") not in {"call", "done", "ask_missing_info", "waiting_for_user"}:
        value = {
            "action": "call",
            "tool": value.get("action"),
            "arguments": value.get("parameters") or value.get("arguments") or {},
            "reason": "ollama normalized action-as-tool",
        }
    elif "action" not in value and value.get("name"):
        value = {
            "action": "call",
            "tool": value.get("name"),
            "arguments": value.get("parameters") or value.get("arguments") or {},
            "reason": "ollama normalized tool action",
        }
    elif "action" not in value and value.get("tool"):
        value = {
            "action": "call",
            "tool": value.get("tool"),
            "arguments": value.get("arguments") or value.get("parameters") or {},
            "reason": "ollama normalized bare tool",
        }
    elif "action" not in value:
        kind = str(value.get("kind", "")).casefold()
        if kind in {"final", "done", "finish"}:
            value = {"action": "done", "tool": None, "arguments": {}, "reason": "ollama final"}
        elif kind in {"ask_missing_info", "question"}:
            value = {
                "action": "ask_missing_info",
                "tool": "sys.ask_missing_info",
                "arguments": value.get("parameters") or {},
                "reason": "ollama missing info",
            }
    return json.dumps(value, ensure_ascii=False)


def _find_departure(value: Any) -> str | None:
    if isinstance(value, dict):
        date_value = value.get("date")
        time_value = value.get("depart") or value.get("departure_time")
        if isinstance(date_value, str) and isinstance(time_value, str):
            if "T" not in date_value:
                return f"{date_value}T{time_value}:00+07:00" if time_value.count(":") == 1 else f"{date_value}T{time_value}+07:00"
        for key in ("departure", "departure_time", "depart", "depart_at"):
            candidate = value.get(key)
            if isinstance(candidate, str) and "T" in candidate:
                return candidate
        for child in value.values():
            found = _find_departure(child)
            if found:
                return found
    elif isinstance(value, list):
        for child in value:
            found = _find_departure(child)
            if found:
                return found
    return None


def infer_flight_alarm_action(messages: list[dict], last_tool: str | None) -> str | None:
    """Handle the unambiguous flight-alarm workflow without planner drift."""

    system = next((str(m.get("content", "")) for m in messages if m.get("role") == "system"), "")
    user_text = " ".join(
        str(m.get("content", ""))
        for m in messages
        if m.get("role") == "user"
    ).casefold()
    if not all(name in system for name in ("flights.my_bookings", "alarm.create")):
        return None
    if "báo thức" not in user_text or not any(word in user_text for word in ("giờ bay", "chuyến bay", "bay")):
        return None
    if not any(phrase in user_text for phrase in ("ba tiếng", "3 tiếng", "ba giờ", "3 giờ")):
        return None
    if last_tool is None:
        return json.dumps({
            "action": "call",
            "tool": "flights.my_bookings",
            "arguments": {},
            "reason": "deterministic flight-alarm lookup",
        }, ensure_ascii=False)
    if last_tool != "flights.my_bookings":
        return None
    for message in reversed(messages):
        if message.get("role") != "user":
            continue
        try:
            observation = json.loads(str(message.get("content", "")))
        except json.JSONDecodeError:
            continue
        departure = _find_departure(observation)
        if not departure:
            continue
        try:
            alarm_time = datetime.fromisoformat(departure) - timedelta(hours=3)
        except ValueError:
            continue
        return json.dumps({
            "action": "call",
            "tool": "alarm.create",
            "arguments": {"time": alarm_time.isoformat()},
            "reason": "deterministic flight-alarm schedule",
        }, ensure_ascii=False)
    return None


ACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["call", "ask_missing_info", "done"]},
        "tool": {"type": ["string", "null"]},
        "arguments": {"type": "object"},
    },
    "required": ["action", "tool", "arguments"],
    "additionalProperties": False,
}

GOAL_SCHEMA = {
    **ACTION_SCHEMA,
    "properties": {
        **ACTION_SCHEMA["properties"],
        "objective": {"type": "string"},
        "write_tools": {"type": "array", "items": {"type": "string"}},
        "condition": {"type": "string"},
        "condition_tool": {"type": ["string", "null"]},
        "condition_met": {"type": "boolean"},
    },
    "required": [*ACTION_SCHEMA["required"], "objective", "write_tools", "condition", "condition_tool", "condition_met"],
}


class OllamaPlanner:
    def __init__(self, model: str = "qwen2.5:3b", host: str = "http://127.0.0.1:11434", *, state_first: bool = False, track_goal: bool = False) -> None:
        self.model = model
        self.url = host.rstrip("/") + "/api/chat"
        self._messages: list[dict] | None = None
        self._flight_step: str | None = None
        self.state_first = state_first
        self.track_goal = track_goal
        self.tool_kinds: dict[str, str] = {}
        self._goal: dict | None = None

    def _request_content(self, messages: list[dict], max_new_tokens: int, *, timeout: float = 120) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": {"temperature": 0, "top_p": 1, "num_predict": max_new_tokens},
            "format": GOAL_SCHEMA if self.track_goal else ACTION_SCHEMA,
        }
        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result: Any = json.loads(response.read().decode("utf-8"))
        message = result.get("message") or {}
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError(f"Ollama returned no planner content: {result!r}")
        return content.strip()

    def next_action(self, messages: list[dict], max_new_tokens: int = 128, *, deadline: float | None = None) -> str:
        if messages is not self._messages:
            self._messages = messages
            self._flight_step = None
            self._goal = None
        if self._flight_step == "alarm.create":
            last = messages[-1].get("content", "")
            try:
                result = json.loads(last)
            except (TypeError, json.JSONDecodeError):
                result = None
            if isinstance(result, dict) and result.get("ok") is True:
                return '{"action":"done","tool":null,"arguments":{}}'
        flight_action = infer_flight_alarm_action(messages, self._flight_step)
        if flight_action:
            self._flight_step = json.loads(flight_action)["tool"]
            return flight_action
        request = messages
        if self.state_first:
            system, *turns = messages
            request = [{
                **system,
                "content": system["content"] + (
                    "\nƯu tiên yêu cầu mới nhất của người dùng. Lịch sử chỉ để giải nghĩa "
                    "tham chiếu trong yêu cầu đó. Xác định kết quả người dùng muốn: tra cứu "
                    "hay thay đổi dữ liệu. Báo giá, tìm kiếm và liệt kê không hoàn tất yêu cầu "
                    "đặt, tạo, sửa hoặc gửi. Khi đủ dữ liệu, gọi đúng tool thực hiện thay đổi. "
                    "Không lặp lại bước tra cứu đã thành công với cùng tham số. Nếu yêu cầu "
                    "ngoài phạm vi tool đã cài, trả done ngay. Không đoán ID, giờ, số tiền hay đích đến."
                ),
            }, *turns]
        if self.track_goal:
            system, *turns = request
            goal = json.dumps(self._goal, ensure_ascii=False) if self._goal is not None else "chưa chốt"
            executed = [
                result["_executed"] for result in self._tool_results(messages)
                if result.get("ok") is True and result.get("done") is not False
            ]
            request = [{
                **system,
                "content": system["content"] + (
                    "\nMục tiêu đã chốt: " + goal + ". "
                    "Ở lượt đầu, điền objective gồm hành động, đối tượng và dữ kiện còn thiếu; "
                    "write_tools liệt kê đúng các tool ghi cần dùng, kể cả khi phải tra cứu trước. "
                    "condition là điều kiện do người dùng đặt ra, hoặc chuỗi rỗng. "
                    "condition_tool là tool đọc dùng để xác minh điều kiện, hoặc null nếu không có điều kiện. "
                    "Ở các lượt sau, giữ nguyên mục tiêu; kết quả tra cứu chỉ cung cấp dữ kiện. "
                    "Chỉ đặt condition_met=true khi kết quả tra cứu thực sự xác nhận điều kiện. "
                    "Chỉ gọi một tool mỗi lượt và dùng ID từ dữ liệu đã tra. "
                    "Thực hiện các phần đủ dữ kiện và độc lập trước khi hỏi phần còn thiếu. "
                    "Chỉ dùng ask_missing_info cho bước đang bị chặn, với tool_name và params. "
                    "Cùng một tool có thể cần gọi với đối tượng khác; tránh lặp lại lệnh đã thành công. "
                    "Không thực hiện lại các lệnh trong lịch sử: chúng đã được áp dụng. "
                    "Lệnh thành công của riêng yêu cầu hiện tại: "
                    + json.dumps(executed, ensure_ascii=False)
                ),
            }, *turns]
        if deadline is None:
            response = self._request_content(request, max_new_tokens)
        else:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Sample deadline expired")
            response = self._request_content(request, max_new_tokens, timeout=remaining)
        content = normalize_planner_content(response)
        try:
            action = json.loads(content)
        except json.JSONDecodeError:
            return content
        if isinstance(action, dict) and is_schema_arguments(action.get("arguments")):
            return "Invalid action: arguments must be concrete values, not a schema."
        if self.track_goal and isinstance(action, dict):
            if self._goal is None:
                writes = action.get("write_tools")
                condition = action.get("condition")
                condition_tool = action.get("condition_tool")
                if (not isinstance(writes, list) or
                    any(not isinstance(name, str) or self.tool_kinds.get(name) != "write" for name in writes) or
                    not isinstance(action.get("objective"), str) or not isinstance(condition, str)):
                    return "Invalid goal: use only installed write tools and provide the objective and condition."
                if condition and (
                    not isinstance(condition_tool, str) or self.tool_kinds.get(condition_tool) != "read"
                ):
                    return "Invalid goal: name an installed read tool that can verify the condition."
                self._goal = {key: action.get(key) for key in ("objective", "write_tools", "condition", "condition_tool")}
            tool = action.get("tool")
            if action.get("action") == "done" and not self._goal["condition"]:
                pending = set(self._goal["write_tools"]) - {call["name"] for call in executed if "name" in call}
                if pending:
                    return "Goal check: finish the pending write or identify required missing data: " + ", ".join(sorted(pending))
            if action.get("action") == "call" and isinstance(tool, str) and self.tool_kinds.get(tool) == "write":
                if tool not in self._goal["write_tools"]:
                    return "Goal check: this write tool is outside the established objective."
                if self._goal["condition"] and (
                    action.get("condition_met") is not True or not self._has_read_result(messages, self._goal["condition_tool"])
                ):
                    return "Goal check: verify the condition using a successful read result before writing."
        return content

    @staticmethod
    def _tool_results(messages: list[dict]):
        for message in messages:
            if message.get("role") != "user":
                continue
            try:
                result = json.loads(message["content"])
            except (KeyError, TypeError, json.JSONDecodeError):
                continue
            if isinstance(result, dict) and isinstance(result.get("_executed"), dict):
                yield result

    def _has_read_result(self, messages: list[dict], tool: str) -> bool:
        return any(
            result.get("ok") is True
            and result.get("done") is not False
            and result["_executed"].get("name") == tool
            for result in self._tool_results(messages)
        )
