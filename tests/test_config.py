from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from src.common.config import Config, load_config


def test_load_config_defaults_and_derived_paths(tmp_path: Path) -> None:
    config = load_config(tmp_path, "train")

    assert isinstance(config, Config)
    assert config.root == tmp_path.resolve()
    assert config.model_gipformer_dir == config.root / "models" / "gipformer1.5-68M-rnnt"
    assert config.model_qwen_dir == config.root / "models" / "Qwen3.5-4B"
    assert config.result_dir == config.root / "result"
    assert config.log_dir == config.root / "logs"
    assert config.dataset_root is None
    assert config.MAX_TOOL_CALLS == 8
    assert config.MAX_AGENT_TURNS == 8
    assert config.MAX_PARSE_RETRIES == 2
    assert config.SOFT_DEADLINE_SEC == 25.0
    assert config.HARD_DEADLINE_SEC == 29.0

    with pytest.raises(FrozenInstanceError):
        config.seed = 7  # type: ignore[misc]


def test_load_config_accepts_separate_dataset_root(tmp_path: Path) -> None:
    dataset_root = tmp_path / "mounted-data"
    config = load_config(tmp_path / "source", "public_test", dataset_root=dataset_root)
    assert config.dataset_root == dataset_root.resolve()
