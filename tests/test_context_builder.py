from src.agent.context_builder import ContextBuilder
from src.common.config import load_config


def _catalog() -> dict:
    return {
        "apps": [
            {
                "id": "calendar",
                "tools": [
                    {
                        "name": "calendar.create_event",
                        "kind": "write",
                        "description": "Tạo lịch",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "title": {"type": "string", "description": "Tên", "x-secret": "drop"},
                                "when": {"type": "string", "x-ref": "calendar.events"},
                            },
                            "required": ["title"],
                            "additionalProperties": False,
                        },
                        "returns": "event",
                    }
                ],
            },
            {"id": "music", "tools": [{"name": "music.play", "description": "Phát nhạc"}]},
        ]
    }


def test_only_installed_tools_and_reduced_schema(tmp_path) -> None:
    builder = ContextBuilder(load_config(tmp_path, "train"), catalog=_catalog())
    schemas = builder.build_tool_schemas({"calendar": {"tools": ["calendar.create_event"]}}, _catalog())
    assert [schema["name"] for schema in schemas] == ["calendar.create_event"]
    assert schemas[0]["parameters"]["properties"]["when"] == {"type": "string", "x-ref": "calendar.events"}
    assert "additionalProperties" not in schemas[0]["parameters"]


def test_relative_time_and_history_are_in_messages(tmp_path) -> None:
    builder = ContextBuilder(load_config(tmp_path, "train"), catalog=_catalog())
    item = {
        "context": {
            "current_time": "2026-11-28T07:10:00+07:00",
            "timezone": "Asia/Ho_Chi_Minh",
            "location": {"lat": 1, "lng": 2},
            "user_profile": {"name": "Linh"},
            "installed_apps": {"calendar": {"tools": ["calendar.create_event"]}},
        }
    }
    messages = builder.build_messages(item, "Đặt lịch vào mai", [{"role": "assistant", "content": "Đã rõ"}])
    assert messages[1] == {"role": "assistant", "content": "Đã rõ"}
    assert "2026-11-29T07:10:00+07:00" in messages[-1]["content"]
    assert "music.play" not in messages[0]["content"]
    assert "location" in messages[0]["content"]


def test_context_budget_drops_oldest_history(tmp_path) -> None:
    cfg = load_config(tmp_path, "train", MAX_CONTEXT_TOKENS=120, MAX_NEW_TOKENS=20)
    builder = ContextBuilder(cfg, catalog=_catalog())
    item = {
        "context": {
            "current_time": "2026-11-28T07:10:00+07:00",
            "timezone": "Asia/Ho_Chi_Minh",
            "installed_apps": {},
        }
    }
    history = [{"role": "user", "content": "old " * 100}, {"role": "assistant", "content": "new " * 100}]
    messages = builder.build_messages(item, "current request", history)
    assert messages[0]["role"] == "system"
    assert messages[-1]["content"] == "current request"
    assert len(messages) == 2
