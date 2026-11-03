from pathlib import Path

import pytest

from scripts.check_parameters import qwen_parameter_count, verify


def test_parameter_checker_reports_missing_shards(tmp_path: Path):
    (tmp_path / "model.safetensors.index.json").write_text('{"weight_map":{"x":"shard.safetensors"}}', encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="missing Qwen shard"):
        qwen_parameter_count(tmp_path)


def test_parameter_verifier_includes_gipformer_budget(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("scripts.check_parameters.qwen_parameter_count", lambda _: 4_000_000_000)
    result = verify(tmp_path, "rev", "bfloat16", gipformer_parameters=68_000_000)
    assert result["system_parameters"] == 4_068_000_000
    assert result["system_lt_6b"] is True

