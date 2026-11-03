import json

from src.agent.context_builder import ContextBuilder
from src.agent.schema import SchemaValidator
from src.common.config import load_config
from src.inference.run import ReactAgentLoop


class Planner:
    def __init__(self, outputs):
        self.outputs = iter(outputs)

    def next_action(self, messages, max_new_tokens):
        return next(self.outputs)


class Env:
    def __init__(self):
        self.calls = []

    def validate(self, name, arguments):
        return {"ok": True}

    def call(self, name, arguments):
        self.calls.append({"name": name, "arguments": arguments})
        return {"ok": True, "done": True}


def _loop(tmp_path, outputs):
    cfg = load_config(tmp_path, "train", ENABLE_REACT=True)
    return ReactAgentLoop(
        Planner(outputs), SchemaValidator(), ContextBuilder(cfg, catalog={"apps": []}), cfg
    )


def test_react_strips_thinking_but_keeps_raw_message(tmp_path):
    env = Env()
    loop = _loop(tmp_path, ['<think>private reasoning</think>{"action":"done"}'])
    state = loop.run({"id": "react-1", "context": {}}, env, "hello", [])
    assert state.stop_reason == "done"
    assert "private reasoning" in state.messages[-1]["content"]


def test_react_parses_json_after_thinking(tmp_path):
    env = Env()
    raw = '<think>find nothing</think>{"action":"call","tool":"x","arguments":{}}'
    state = _loop(tmp_path, [raw, '{"action":"done"}']).run(
        {"id": "react-2", "context": {}}, env, "hello", []
    )
    assert state.tool_calls_count == 1
    assert env.calls[0]["name"] == "x"


def test_empty_json_becomes_parse_error(tmp_path):
    env = Env()
    state = _loop(tmp_path, ["<think>only thought</think>"] * 3).run(
        {"id": "react-3", "context": {}}, env, "hello", []
    )
    assert state.stop_reason == "parse_error"
    assert state.parse_retries == 3
