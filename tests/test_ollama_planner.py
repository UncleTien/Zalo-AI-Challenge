import json

from src.agent.ollama_planner import (
    OllamaPlanner,
    extract_planned_calls,
    infer_flight_alarm_action,
    is_schema_arguments,
    normalize_planner_content,
)


def test_goal_tracking_rejects_unrelated_write_and_unverified_condition(monkeypatch):
    planner = OllamaPlanner(track_goal=True)
    planner.tool_kinds = {"orders.cancel": "write", "orders.return": "write", "orders.lookup": "read"}
    replies = iter([
        {"action": "call", "tool": "orders.lookup", "arguments": {},
         "objective": "cancel", "write_tools": ["orders.cancel"], "condition": "not shipped",
         "condition_tool": "orders.lookup"},
        {"action": "call", "tool": "orders.return", "arguments": {}},
        {"action": "call", "tool": "orders.cancel", "arguments": {}, "condition_met": True},
        {"action": "call", "tool": "orders.cancel", "arguments": {}, "condition_met": True},
    ])
    monkeypatch.setattr(planner, "_request_content", lambda messages, limit: json.dumps(next(replies)))
    messages = [{"role": "system", "content": "tools"}, {"role": "user", "content": "cancel if not shipped"}]
    assert json.loads(planner.next_action(messages))["tool"] == "orders.lookup"
    assert "outside" in planner.next_action(messages)
    assert "verify" in planner.next_action(messages)
    messages.append({"role": "user", "content": '{"ok":true,"_executed":{"name":"orders.lookup"},"shipped":false}'})
    assert json.loads(planner.next_action(messages))["tool"] == "orders.cancel"


def test_goal_tracking_reports_pending_write_on_early_done(monkeypatch):
    from src.agent.schema import ParseError, SchemaValidator
    import pytest

    planner = OllamaPlanner(track_goal=True)
    planner.tool_kinds = {"orders.cancel": "write"}
    monkeypatch.setattr(planner, "_request_content", lambda messages, limit: json.dumps({
        "action": "done", "tool": None, "arguments": {}, "objective": "cancel order",
        "write_tools": ["orders.cancel"], "condition": "", "condition_tool": None,
    }))
    messages = [{"role": "system", "content": "tools"}, {"role": "user", "content": "cancel order"}]
    with pytest.raises(ParseError, match="pending write.*orders.cancel"):
        SchemaValidator().parse_intent(planner.next_action(messages))


def test_planner_replans_after_observation_instead_of_executing_queued_call(monkeypatch):
    planner = OllamaPlanner()
    replies = iter([
        '{"tool_calls":[{"name":"weather.get_forecast"},{"name":"sms.send"}]}',
        '{"action":"done","tool":null,"arguments":{}}',
    ])
    monkeypatch.setattr(planner, "_request_content", lambda messages, limit: next(replies))
    messages = [{"role": "user", "content": "Send an SMS only if it rains."}]
    first = planner.next_action(messages)
    assert json.loads(first)["tool"] == "weather.get_forecast"
    messages.extend([
        {"role": "assistant", "content": first},
        {"role": "user", "content": '{"ok":true,"condition":"sunny"}'},
    ])
    assert json.loads(planner.next_action(messages))["action"] == "done"


def test_normalize_tool_name_schema_to_agent_action():
    result = json.loads(normalize_planner_content('{"action":"weather.get_current","parameters":{"location":"Hà Nội"}}'))

    assert result == {
        "action": "call",
        "tool": "weather.get_current",
        "arguments": {"location": "Hà Nội"},
        "reason": "ollama normalized action-as-tool",
    }


def test_normalize_missing_info_schema():
    result = json.loads(normalize_planner_content('{"kind":"ask_missing_info","parameters":{"tool_name":"phone.call","params":["contact_id"]}}'))

    assert result["action"] == "ask_missing_info"
    assert result["tool"] == "sys.ask_missing_info"


def test_normalize_plan_array_to_first_agent_action():
    result = json.loads(normalize_planner_content('{"tool_calls":[{"name":"calendar.list_events","arguments":{}},{"name":"alarm.create","arguments":{"time":"07:00"}}]}'))

    assert result["action"] == "call"
    assert result["tool"] == "calendar.list_events"
    assert result["arguments"] == {}


def test_normalize_tool_name_observation_schema():
    result = json.loads(normalize_planner_content('{"tool_name":"calendar.list_events","parameters":{},"result":{"ok":true}}'))

    assert result["action"] == "call"
    assert result["tool"] == "calendar.list_events"


def test_extract_planned_calls_keeps_remaining_actions():
    remaining = extract_planned_calls('{"tool_calls":[{"name":"a","arguments":{}},{"name":"b","arguments":{}}]}')

    assert remaining == [{"name": "b", "arguments": {}}]


def test_normalize_bare_tool_object_to_call():
    result = json.loads(normalize_planner_content('{"tool":"weather.get_forecast","arguments":{"date":"2026-11-15"}}'))

    assert result["action"] == "call"
    assert result["tool"] == "weather.get_forecast"


def test_normalize_tool_sequence_to_first_call():
    result = json.loads(normalize_planner_content('{"tool_sequence":["weather.get_forecast","calendar.list_events"]}'))

    assert result["action"] == "call"
    assert result["tool"] == "weather.get_forecast"


def test_normalize_object_action_without_crashing():
    result = json.loads(normalize_planner_content('{"action":{"name":"weather.get_current","arguments":{}}}'))

    assert result["action"] == "call"
    assert result["tool"] == "weather.get_current"


def test_detect_schema_instead_of_real_arguments():
    assert is_schema_arguments({"type": "object", "properties": {}, "required": []})
    assert not is_schema_arguments({"time": "2026-11-15T16:00:00+07:00"})


def test_flight_alarm_controller_queries_booking_then_sets_alarm():
    messages = [
        {"role": "system", "content": '"flights.my_bookings" "alarm.create"'},
        {"role": "user", "content": "Đặt báo thức trước giờ bay ba tiếng giúp mình nhé"},
    ]
    first = infer_flight_alarm_action(messages, None)
    messages.extend([
        {"role": "assistant", "content": first},
        {"role": "user", "content": '{"ok":true,"bookings":[{"departure":"2026-11-15T19:00:00+07:00"}]}'},
    ])
    second = infer_flight_alarm_action(messages, "flights.my_bookings")

    assert json.loads(first)["tool"] == "flights.my_bookings"
    assert json.loads(second)["arguments"]["time"] == "2026-11-15T16:00:00+07:00"


def test_flight_alarm_controller_handles_toolenv_date_and_depart_fields():
    messages = [
        {"role": "system", "content": '"flights.my_bookings" "alarm.create"'},
        {"role": "user", "content": "Đặt báo thức trước giờ bay ba tiếng"},
        {"role": "assistant", "content": "{}"},
        {"role": "user", "content": '{"bookings":[{"flight":{"date":"2026-11-15","depart":"19:00"}}]}'},
    ]

    result = json.loads(infer_flight_alarm_action(messages, "flights.my_bookings"))

    assert result["tool"] == "alarm.create"
    assert result["arguments"]["time"] == "2026-11-15T16:00:00+07:00"
