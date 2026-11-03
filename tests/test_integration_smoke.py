import json
import sys
import types

from hypothesis import HealthCheck, given, strategies as st, settings

from src.common.config import load_config
from src.inference.run import infer


class FakeEnv:
    def __init__(self, split, sample_id, root):
        self.calls = []

    def validate(self, name, arguments):
        return {"ok": True}

    def call(self, name, arguments):
        self.calls.append({"name": name, "arguments": arguments})
        return {"ok": True, "done": True}

    def get_tool_calls(self):
        return list(self.calls)

    def get_state_hash(self):
        return "c" * 64


class FakeASR:
    def transcribe_file(self, path):
        return "Hôm nay có lịch gì?"


class DonePlanner:
    def next_action(self, messages, max_new_tokens):
        return '{"action":"done","tool":null,"arguments":{},"reason":"no-op"}'


def test_infer_is_deterministic_and_submission_shaped(tmp_path, monkeypatch):
    fake_module = types.SimpleNamespace(ToolEnv=FakeEnv)
    monkeypatch.setitem(sys.modules, "zaic_tools", fake_module)
    (tmp_path / "train").mkdir(exist_ok=True)
    (tmp_path / "train" / "train.jsonl").write_text("{}\n", encoding="utf-8")
    cfg = load_config(tmp_path, "train")
    item = {
        "id": "fixture",
        "audio": "audio.wav",
        "context": {
            "current_time": "2026-11-28T07:10:00+07:00",
            "timezone": "Asia/Ho_Chi_Minh",
            "installed_apps": {},
        },
        "history": [],
    }
    first = infer(item, cfg, FakeASR(), DonePlanner())
    second = infer(item, cfg, FakeASR(), DonePlanner())
    assert first == second
    assert set(first) == {"id", "tool_calls", "state_hash"}
    assert first["id"] == "fixture"
    assert first["tool_calls"] == []
    assert len(first["state_hash"]) == 64


@given(sample_id=st.sampled_from(["a", "b", "c"]))
# Feature: lifemate-agent, Property 9: Pipeline deterministic
@settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_property_infer_deterministic(tmp_path, monkeypatch, sample_id):
    monkeypatch.setitem(sys.modules, "zaic_tools", types.SimpleNamespace(ToolEnv=FakeEnv))
    (tmp_path / "train").mkdir(exist_ok=True)
    (tmp_path / "train" / "train.jsonl").write_text("{}\n", encoding="utf-8")
    cfg = load_config(tmp_path, "train")
    item = {"id": sample_id, "audio": "audio.wav", "context": {"current_time": "2026-11-28T07:10:00+07:00", "timezone": "Asia/Ho_Chi_Minh", "installed_apps": {}}, "history": []}
    assert infer(item, cfg, FakeASR(), DonePlanner()) == infer(item, cfg, FakeASR(), DonePlanner())

