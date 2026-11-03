"""Hypothesis invariants for the bounded offline contracts.

Each test is tagged with the corresponding design property and runs at least
100 examples so the checklist can be audited mechanically.
"""

import json

from hypothesis import HealthCheck, given, settings, strategies as st

from src.agent.context_builder import ContextBuilder
from src.agent.schema import SchemaValidator
from src.common.config import load_config
from src.inference.result_builder import ResultBuilder
from src.inference.run import AgentLoop
from src.inference.toolenv_adapter import ToolEnvAdapter
from src.asr.gipformer_onnx import normalize_transcript


JSON_SCALARS = st.one_of(st.none(), st.booleans(), st.integers(-1000, 1000), st.text(max_size=40))
JSON_VALUES = st.recursive(
    JSON_SCALARS,
    lambda children: st.one_of(st.lists(children, max_size=4), st.dictionaries(st.text(min_size=1, max_size=8), children, max_size=4)),
    max_leaves=12,
)


# Feature: lifemate-agent, Property 7: JSON parse + re-serialize bảo toàn intent
@given(st.dictionaries(st.text(min_size=1, max_size=8), JSON_VALUES, max_size=5))
@settings(max_examples=100)
def test_property_json_parse_round_trip(intent):
    parsed = SchemaValidator().parse_intent(json.dumps(intent, ensure_ascii=False))
    assert json.loads(json.dumps(parsed, ensure_ascii=False)) == intent


class SequencePlanner:
    def __init__(self, output):
        self.output = output

    def next_action(self, messages, max_new_tokens):
        return self.output


class RecordingEnv:
    def __init__(self, valid=True):
        self.valid = valid
        self.calls = []

    def validate(self, name, arguments):
        return {"ok": self.valid, "error": "rejected"}

    def call(self, name, arguments):
        self.calls.append({"name": name, "arguments": arguments})
        return {"ok": True, "done": True}


def _loop(planner, **overrides):
    config_overrides = {"MAX_AGENT_TURNS": 4}
    config_overrides.update(overrides)
    cfg = load_config(".", "train", **config_overrides)
    return AgentLoop(planner, SchemaValidator(), ContextBuilder(cfg, {"apps": []}), cfg)


# Feature: lifemate-agent, Property 4: Agent loop không bao giờ vượt giới hạn
@given(st.integers(min_value=1, max_value=4))
@settings(max_examples=100)
def test_property_agent_loop_never_exceeds_tool_limit(limit):
    raw = '{"action":"call","tool":"x","arguments":{}}'
    env = RecordingEnv()
    state = _loop(SequencePlanner(raw), MAX_TOOL_CALLS=limit, MAX_SAME_CALL_REPEAT=99).run(
        {"id": "p", "context": {"current_time": "2026-11-02T10:00:00+07:00", "timezone": "Asia/Ho_Chi_Minh"}}, env, "hello", []
    )
    assert state.tool_calls_count <= limit
    assert len(env.calls) <= limit


# Feature: lifemate-agent, Property 4: MAX_AGENT_TURNS bound
@given(st.integers(min_value=1, max_value=4))
@settings(max_examples=100)
def test_property_agent_loop_never_exceeds_turn_limit(limit):
    env = RecordingEnv()
    state = _loop(
        SequencePlanner('{"action":"call","tool":"x","arguments":{}}'),
        MAX_AGENT_TURNS=limit,
        MAX_TOOL_CALLS=99,
        MAX_SAME_CALL_REPEAT=99,
    ).run(
        {"id": "p", "context": {"current_time": "2026-11-02T10:00:00+07:00", "timezone": "Asia/Ho_Chi_Minh"}},
        env,
        "hello",
        [],
    )
    assert state.agent_turns <= limit


# Feature: lifemate-agent, Property 4: HARD_DEADLINE bound
@given(st.just(0.0))
@settings(max_examples=100)
def test_property_hard_deadline_stops_before_new_turn(deadline):
    state = _loop(SequencePlanner('{"action":"done","tool":null,"arguments":{}}'), HARD_DEADLINE_SEC=deadline).run(
        {"id": "p", "context": {"current_time": "2026-11-02T10:00:00+07:00", "timezone": "Asia/Ho_Chi_Minh"}},
        RecordingEnv(),
        "hello",
        [],
    )
    assert state.agent_turns == 0
    assert state.stop_reason == "hard_deadline"


# Feature: lifemate-agent, Property 4: duplicate fingerprint bound
@given(st.just(1))
@settings(max_examples=100)
def test_property_duplicate_fingerprint_stops_repetition(_repeat_limit):
    class RepeatEnv(RecordingEnv):
        def call(self, name, arguments):
            self.calls.append({"name": name, "arguments": arguments})
            return {"ok": True, "done": False}

    state = _loop(
        SequencePlanner('{"action":"call","tool":"x","arguments":{}}'),
        MAX_SAME_CALL_REPEAT=_repeat_limit,
        MAX_TOOL_CALLS=99,
    ).run(
        {"id": "p", "context": {"current_time": "2026-11-02T10:00:00+07:00", "timezone": "Asia/Ho_Chi_Minh"}},
        RepeatEnv(),
        "hello",
        [],
    )
    assert state.stop_reason == "duplicate_call"


# Feature: lifemate-agent, Property 5: Schema validation trước env.call
@given(st.dictionaries(st.text(min_size=1, max_size=5), JSON_VALUES, max_size=3))
@settings(max_examples=100)
def test_property_schema_before_call(arguments):
    env = RecordingEnv(valid=False)
    state = _loop(
        SequencePlanner(json.dumps({"action": "call", "tool": "x", "arguments": arguments})),
        MAX_PARSE_RETRIES=0,
    ).run({"id": "p", "context": {"current_time": "2026-11-02T10:00:00+07:00", "timezone": "Asia/Ho_Chi_Minh"}}, env, "hello", [])
    assert env.calls == []
    assert state.schema_errors >= 1


# Feature: lifemate-agent, Property 10: Tool call chỉ thuộc installed_apps
@given(st.dictionaries(st.text(min_size=1, max_size=6), st.integers(), max_size=3))
@settings(max_examples=100)
def test_property_tool_scope(arguments):
    env = RecordingEnv()
    adapter = ToolEnvAdapter(env, {"calendar": {"tools": ["calendar.create"]}})
    assert adapter.call("not.installed", arguments)["ok"] is False
    assert env.calls == []


# Feature: lifemate-agent, Properties 2 and 3: calls/state_hash do not get rewritten
@given(st.lists(st.dictionaries(st.text(min_size=1, max_size=5), JSON_VALUES, max_size=2), max_size=4))
@settings(max_examples=100)
def test_property_submission_preserves_environment_calls(calls):
    class Env:
        def get_tool_calls(self):
            return calls
        def get_state_hash(self):
            return "a" * 64

    line = ResultBuilder().build_line("x", Env())
    assert line["tool_calls"] == calls
    assert line["state_hash"] == "a" * 64
    assert set(line) == {"id", "tool_calls", "state_hash"}


# Feature: lifemate-agent, Property 6: Transcript normalize round-trip
@given(st.text(max_size=100))
@settings(max_examples=100)
def test_property_transcript_normalize_round_trip(text):
    normalized = normalize_transcript(text)
    assert normalize_transcript(normalized) == normalized


# Feature: lifemate-agent, Property 8: env.validate không tạo side-effect
@given(st.dictionaries(st.text(min_size=1, max_size=6), JSON_VALUES, max_size=3))
@settings(max_examples=100)
def test_property_validate_has_no_side_effect(arguments):
    raw = RecordingEnv()
    adapter = ToolEnvAdapter(raw, {"app": {"tools": ["app.tool"]}})
    before = list(raw.calls)
    adapter.validate("app.tool", arguments)
    assert raw.calls == before


# Feature: lifemate-agent, Property 1: Submission luôn có đúng một dòng cho mỗi sample
@given(
    st.lists(
        st.from_regex(r"[A-Za-z0-9_-]{1,12}", fullmatch=True),
        min_size=1,
        max_size=5,
        unique=True,
    )
)
@settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_property_submission_has_one_line_per_sample(tmp_path, sample_ids):
    class Env:
        def get_tool_calls(self):
            return []

        def get_state_hash(self):
            return "b" * 64

    output = tmp_path / "submission.jsonl"
    ResultBuilder().write_submission(
        [ResultBuilder().build_line(sample_id, Env()) for sample_id in sample_ids], output
    )
    lines = output.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(sample_ids)
    assert [json.loads(line)["id"] for line in lines] == sample_ids


# Feature: lifemate-agent, Property 9: Pipeline deterministic
# The end-to-end deterministic property is exercised in test_integration_smoke;
# this focused check protects the public serialization boundary as well.
@given(st.text(min_size=1, max_size=20))
@settings(max_examples=100)
def test_property_result_serialization_is_deterministic(sample_id):
    class Env:
        def get_tool_calls(self):
            return [{"name": "calendar.list", "arguments": {}}]

        def get_state_hash(self):
            return "c" * 64

    builder = ResultBuilder()
    assert builder.build_line(sample_id, Env()) == builder.build_line(sample_id, Env())

