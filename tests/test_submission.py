import json
from datetime import datetime, timezone

from src.inference.result_builder import AgentRunLog, ResultBuilder, ToolCallRecord


class Env:
    def __init__(self):
        self.calls = [{"name": "x", "arguments": {"a": 1}}]
        self.hash = "b" * 64

    def get_tool_calls(self):
        return self.calls

    def get_state_hash(self):
        return self.hash


def test_submission_has_exact_public_fields_and_one_line_per_result(tmp_path):
    builder = ResultBuilder()
    env = Env()
    path = tmp_path / "submission.jsonl"
    builder.write_submission([builder.build_line("a", env), builder.build_fallback_line("b", env)], path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    data = [json.loads(line) for line in lines]
    assert set(data[0]) == {"id", "tool_calls", "state_hash"}
    assert data[0]["tool_calls"] == env.calls
    assert data[0]["state_hash"] == env.hash


def test_run_log_is_separate_and_serializable(tmp_path):
    log = AgentRunLog(
        sample_id="a", elapsed_ms=1.2, agent_turns=1, tool_calls_count=1,
        schema_errors=0, noop_failures=0, parse_retries=0, stop_reason="done",
        records=[ToolCallRecord(1, "x", {}, {"ok": True}, 1.0)],
    )
    path = ResultBuilder().write_run_log(log, tmp_path, datetime(2026, 1, 1, tzinfo=timezone.utc))
    assert path.name == "run_20260101T000000Z.jsonl"
    assert json.loads(path.read_text(encoding="utf-8"))["records"][0]["name"] == "x"


def test_submission_writer_defaults_missing_optional_fields(tmp_path):
    output = tmp_path / "submission.jsonl"
    ResultBuilder().write_submission([{"id": "x"}], output)
    assert json.loads(output.read_text(encoding="utf-8")) == {
        "id": "x",
        "tool_calls": [],
        "state_hash": None,
    }

