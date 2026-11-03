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


def test_noop_counts_only_ok_true_done_false():
    env = Env(result={"ok": True, "done": False})
    state = make_loop(Planner([
        '{"action":"call","tool":"x","arguments":{}}',
        '{"action":"call","tool":"y","arguments":{}}',
    ]), MAX_NOOP_FAILURES=2).run(item(), env, "hi", [])
    assert state.noop_failures == 2
    assert state.stop_reason == "max_noop_failures"


def test_sys_missing_info_is_planner_stop_not_tool_call():
    env = Env()
    state = make_loop(Planner(['{"action":"call","tool":"sys.ask_missing_info","arguments":{}}'])).run(item(), env, "hi", [])
    assert state.stop_reason == "ask_missing_info"
    assert env.calls == []


def test_tool_waiting_field_only_stops():
    env = Env(result={"ok": True, "waiting_for_user": True})
    state = make_loop(Planner(['{"action":"call","tool":"x","arguments":{}}'])).run(item(), env, "hi", [])
    assert state.stop_reason == "waiting_for_user"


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

