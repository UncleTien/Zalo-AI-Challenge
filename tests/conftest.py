"""Shared pytest fixtures for foundation tests."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from src.common.config import load_config


@pytest.fixture
def sample_fixture() -> dict:
    fixture_path = Path(__file__).parent / "fixtures" / "train_fixture.jsonl"
    with fixture_path.open("r", encoding="utf-8") as handle:
        return json.loads(handle.readline())


@pytest.fixture
def mock_config(tmp_path: Path):
    return load_config(tmp_path, "train")


@pytest.fixture
def mock_env() -> Mock:
    env = Mock()
    env.get_tool_calls.return_value = []
    env.get_state_hash.return_value = "0" * 64
    env.validate.return_value = {"ok": True}
    env.call.return_value = {"ok": True, "done": True}
    return env
