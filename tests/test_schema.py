import pytest

from src.agent.schema import ParseError, SchemaError, SchemaValidator


def test_parse_json_and_code_fence() -> None:
    validator = SchemaValidator()
    assert validator.parse_intent('```json\n{"tool":"x","arguments":{}}\n```')["tool"] == "x"


def test_parse_rejects_non_json() -> None:
    with pytest.raises(ParseError):
        SchemaValidator().parse_intent("not json")


def test_validate_does_not_call_tool() -> None:
    class Env:
        def __init__(self):
            self.called = False
        def validate(self, name, arguments):
            assert name == "music.add"
            return {"ok": False, "error": "bad args"}
        def call(self, *args):
            self.called = True

    env = Env()
    assert SchemaValidator().validate_call(env, {"tool": "music.add", "arguments": {}}) == (False, "bad args")
    assert not env.called


def test_normalize_relative_datetime_only_on_datetime_fields() -> None:
    result = SchemaValidator().normalize_arguments(
        {"remind_at": "mai", "amount": "mai", "message": "mai"},
        "2026-11-02T10:00:00+07:00",
        "Asia/Ho_Chi_Minh",
    )
    assert result["remind_at"] == "2026-11-03T10:00:00+07:00"
    assert result["amount"] == "mai"
    assert result["message"] == "mai"


def test_classify_error() -> None:
    validator = SchemaValidator()
    assert validator.classify_error(ParseError()) == "parse_error"
    assert validator.classify_error(SchemaError()) == "schema_error"


def test_datetime_normalization_uses_exact_field_whitelist() -> None:
    result = SchemaValidator().normalize_arguments(
        {"friend_id": "mai", "send": "mai", "scheduled_at": "mai"},
        "2026-11-02T10:00:00+07:00",
        "Asia/Ho_Chi_Minh",
    )
    assert result["friend_id"] == "mai"
    assert result["send"] == "mai"
    assert result["scheduled_at"] == "2026-11-03T10:00:00+07:00"


def test_date_field_stays_date_only() -> None:
    result = SchemaValidator().normalize_arguments(
        {"date": "2026-11-09"},
        "2026-11-02T10:00:00+07:00",
        "Asia/Ho_Chi_Minh",
    )

    assert result["date"] == "2026-11-09"

