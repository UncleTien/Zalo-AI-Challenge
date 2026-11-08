from src.agent.context_builder import ContextBuilder
from src.agent.schema import SchemaValidator
from src.common.config import load_config
from src.inference.run import AgentLoop


class Planner:
    def __init__(self, outputs):
        self.outputs = iter(outputs)

    def next_action(self, messages, max_new_tokens):
        return next(self.outputs)


class Env:
    def __init__(self, valid=True, result=None):
        self.valid = valid
        self.result = result or {"ok": True, "done": True}
        self.calls = []

    def validate(self, name, arguments):
        return {"ok": self.valid, "error": "invalid" if not self.valid else None}

    def call(self, name, arguments):
        self.calls.append((name, arguments))
        return self.result


def make_loop(planner, **overrides):
    cfg = load_config(".", "train", **overrides)
    builder = ContextBuilder(cfg, catalog={"apps": []})
    return AgentLoop(planner, SchemaValidator(), builder, cfg)


def item():
    return {"id": "x", "context": {"current_time": "2026-11-02T10:00:00+07:00", "timezone": "Asia/Ho_Chi_Minh"}}


def test_done_stops_without_tool_call():
    env = Env()
    state = make_loop(Planner(['{"action":"done","tool":null,"arguments":{}}'])).run(item(), env, "hi", [])
    assert state.stop_reason == "done"
    assert env.calls == []


def test_schema_rejection_never_calls_env():
    planner = Planner([
        '{"action":"call","tool":"x","arguments":{}}',
        '{"action":"done","tool":null,"arguments":{}}',
    ])
    env = Env(valid=False)
    state = make_loop(planner).run(item(), env, "hi", [])
    assert state.schema_errors == 1
    assert env.calls == []


def test_tool_call_limit_is_bounded():
    raw = '{"action":"call","tool":"x","arguments":{}}'
    env = Env()
    state = make_loop(Planner([raw, raw, raw]), MAX_TOOL_CALLS=2, MAX_AGENT_TURNS=5).run(item(), env, "hi", [])
    assert state.tool_calls_count == 2
    assert len(env.calls) == 2
    assert state.stop_reason in {"duplicate_call", "max_tool_calls"}


def test_parse_retry_does_not_call_tool():
    env = Env()
    state = make_loop(
        Planner(["bad", "bad", '{"action":"done","tool":null,"arguments":{}}']),
        MAX_PARSE_RETRIES=2,
    ).run(item(), env, "hi", [])
    assert state.parse_retries == 2
    assert env.calls == []
    assert state.stop_reason == "done"


def test_duplicate_feedback_allows_different_next_step():
    read = '{"action":"call","tool":"calendar.list_events","arguments":{}}'
    write = '{"action":"call","tool":"calendar.cancel_event","arguments":{"event_id":"evt_01"}}'
    env = Env()
    state = make_loop(
        Planner([read, read, write, '{"action":"done"}']),
        MAX_SAME_CALL_REPEAT=1,
    ).run(item(), env, "hi", [])
    assert [name for name, _ in env.calls] == ["calendar.list_events", "calendar.cancel_event"]
    assert state.stop_reason == "done"
    assert any("duplicate_call:" in message["content"] for message in state.messages)


def test_noop_counts_only_ok_true_done_false():
    env = Env(result={"ok": True, "done": False})
    state = make_loop(Planner([
        '{"action":"call","tool":"x","arguments":{}}',
        '{"action":"call","tool":"y","arguments":{}}',
    ]), MAX_NOOP_FAILURES=2).run(item(), env, "hi", [])
    assert state.noop_failures == 2
    assert state.stop_reason == "max_noop_failures"


def test_sys_missing_info_is_recorded_before_stopping():
    env = Env(result={"ok": True, "waiting_for_user": True})
    state = make_loop(Planner(['{"action":"ask_missing_info","tool":null,"arguments":{"tool_name":"phone.call","params":["contact_id"]}}'])).run(item(), env, "hi", [])
    assert state.stop_reason == "ask_missing_info"
    assert env.calls == [("sys.ask_missing_info", {"tool_name": "phone.call", "params": ["contact_id"]})]


def test_tool_waiting_field_only_stops():
    env = Env(result={"ok": True, "waiting_for_user": True})
    state = make_loop(Planner(['{"action":"call","tool":"x","arguments":{}}'])).run(item(), env, "hi", [])
    assert state.stop_reason == "waiting_for_user"


def test_profile_aliases_are_resolved_before_tool_validation():
    env = Env()
    sample = item()
    sample["context"]["user_profile"] = {"home_address": "77 Nhà", "work_address": "99 Công ty"}
    raw = '{"action":"call","tool":"ride_hailing.book","arguments":{"pickup":"công ty","dropoff":"nhà","vehicle":"car4"}}'

    make_loop(Planner([raw]), MAX_AGENT_TURNS=1).run(sample, env, "đặt xe", [])

    assert env.calls == [("ride_hailing.book", {"pickup": "99 Công ty", "dropoff": "77 Nhà", "vehicle": "car4"})]


def test_soft_deadline_allows_first_turn_then_stops(tmp_path):
    env = Env()
    cfg = load_config(tmp_path, "train", SOFT_DEADLINE_SEC=0.0, MAX_AGENT_TURNS=5)
    loop = AgentLoop(Planner([
        '{"action":"call","tool":"x","arguments":{}}',
        '{"action":"done","tool":null,"arguments":{}}',
    ]), SchemaValidator(), ContextBuilder(cfg, catalog={"apps": []}), cfg)
    state = loop.run(item(), env, "hi", [])
    assert state.agent_turns == 1
    assert state.stop_reason == "soft_deadline"
    assert list((tmp_path / "logs").glob("run_*.jsonl"))
    assert not (tmp_path / "logs" / "agent_run.jsonl").exists()

