import json
import sys
import types

from scripts.run_public_test import _evaluation_item, run_public_inference
from src.common.config import load_config


class ASR:
    def transcribe_file(self, path):
        return "xin chào"


class Planner:
    def next_action(self, messages, max_new_tokens):
        return '{"action":"done","tool":null,"arguments":{},"reason":"test"}'


class Env:
    def __init__(self, split, sample_id, root):
        self.calls = []
    def validate(self, name, arguments):
        return {"ok": True}
    def call(self, name, arguments):
        self.calls.append({"name": name, "arguments": arguments})
        return {"ok": True, "done": True}
    def get_tool_calls(self):
        return self.calls
    def get_state_hash(self):
        return "d" * 64


def test_public_item_removes_train_supervision():
    item = _evaluation_item({"id": "x", "audio_text": "gold", "label": {"secret": 1}, "context": {}})
    assert "audio_text" not in item
    assert "label" not in item


def test_public_inference_writes_submission_and_separate_report(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "zaic_tools", types.SimpleNamespace(ToolEnv=Env))
    cfg = load_config(tmp_path, "public_test")
    items = [{"id": "public-1", "audio": "a.wav", "context": {"current_time": "2026-11-28T07:10:00+07:00", "timezone": "Asia/Ho_Chi_Minh", "installed_apps": {}}, "history": [], "audio_text": "must not use", "label": {}}]
    output = tmp_path / "submission.jsonl"
    report = tmp_path / "report.json"
    result = run_public_inference(items, cfg, ASR(), Planner(), output, report)
    assert result["split"] == "public_test"
    line = json.loads(output.read_text(encoding="utf-8"))
    assert set(line) == {"id", "tool_calls", "state_hash"}
    assert json.loads(report.read_text(encoding="utf-8"))["samples"] == 1

