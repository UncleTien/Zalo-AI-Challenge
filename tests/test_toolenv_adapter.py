from src.inference.toolenv_adapter import ToolEnvAdapter


class FakeEnv:
    def __init__(self):
        self.calls = []
        self.validated = []

    def validate(self, name, arguments):
        self.validated.append((name, arguments))
        return {"ok": True}

    def call(self, name, arguments):
        self.calls.append({"name": name, "arguments": arguments})
        return {"ok": True, "done": True, "payload": "x" * 300}

    def get_tool_calls(self):
        return self.calls

    def get_state_hash(self):
        return "a" * 64


def test_scope_and_validation_have_no_call_side_effect():
    env = FakeEnv()
    adapter = ToolEnvAdapter(env, {"calendar": {"tools": ["calendar.create"]}})
    assert adapter.validate("music.play", {})["ok"] is False
    assert adapter.get_tool_calls() == []
    assert adapter.validate("calendar.create", {})["ok"] is True
    assert adapter.get_tool_calls() == []


def test_allowed_call_is_delegated_and_observation_bounded():
    env = FakeEnv()
    adapter = ToolEnvAdapter(env, {"calendar": {"tools": ["calendar.create"]}}, max_observation_chars=100)
    result = adapter.call("calendar.create", {})
    assert result["truncated"] is True
    assert len(result["observation"]) <= 100
    assert len(env.calls) == 1


def test_missing_info_tool_is_always_allowed_and_hash_is_delegated():
    env = FakeEnv()
    adapter = ToolEnvAdapter(env, {})
    assert adapter.validate("sys.ask_missing_info", {})["ok"] is True
    assert adapter.get_state_hash() == "a" * 64

