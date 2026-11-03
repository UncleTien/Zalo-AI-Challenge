from pathlib import Path

from zaic_tools import ToolEnv


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "train+public_test"


def test_toolenv_contract_and_rejected_call_logging() -> None:
    env = ToolEnv("public_test", "public_0003", root=DATA_ROOT)
    assert env.get_tool_calls() == []

    validation = env.validate("music.add_to_playlist", {"track_id": "x"})
    assert validation["ok"] is False
    assert env.get_tool_calls() == []

    result = env.call("music.add_to_playlist", {"track_id": "x"})
    assert result["ok"] is False
    assert env.get_tool_calls() == [
        {"name": "music.add_to_playlist", "arguments": {"track_id": "x"}}
    ]
    assert len(env.get_state_hash()) == 64


def test_toolenv_state_hash_is_deterministic_for_same_fixture() -> None:
    first = ToolEnv("public_test", "public_0003", root=DATA_ROOT)
    second = ToolEnv("public_test", "public_0003", root=DATA_ROOT)
    assert first.get_state_hash() == second.get_state_hash()
