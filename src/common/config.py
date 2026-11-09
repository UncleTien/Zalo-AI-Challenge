"""Centralized, immutable configuration for the LifeMate Agent.

All configurable paths and runtime limits are defined here so the rest of the
application does not need to hardcode project layout or competition limits.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any


_PATH_FIELDS = {
    "root",
    "model_gipformer_dir",
    "model_qwen_dir",
    "result_dir",
    "log_dir",
    "dataset_root",
}


@dataclass(frozen=True)
class Config:
    """Runtime configuration shared by all LifeMate modules.

    The dataclass is frozen to prevent a module from silently changing paths,
    limits, or reproducibility settings after initialization.
    """

    # Paths
    root: Path
    split: str
    model_gipformer_dir: Path
    model_qwen_dir: Path
    result_dir: Path
    log_dir: Path
    dataset_root: Path | None = None

    # Reproducibility
    seed: int = 42
    device: str = "cpu"
    dtype: str = "float32"
    timezone: str = "Asia/Ho_Chi_Minh"

    # Agent loop limits
    MAX_TOOL_CALLS: int = 8
    MAX_AGENT_TURNS: int = 8
    MAX_PARSE_RETRIES: int = 2
    MAX_SAME_CALL_REPEAT: int = 2
    MAX_NOOP_FAILURES: int = 2

    # Deadlines
    SOFT_DEADLINE_SEC: float = 25.0
    HARD_DEADLINE_SEC: float = 29.0

    # ASR
    MAX_AUDIO_DURATION_SEC: float = 60.0
    SAMPLE_RATE: int = 16_000

    # LLM
    MAX_CONTEXT_TOKENS: int = 16_384
    MAX_NEW_TOKENS: int = 512
    QWEN_REVISION: str = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"

    # Optional ReAct planner mode
    ENABLE_REACT: bool = False
    ENABLE_TOOL_ROUTER: bool = True
    COMPACT_TOOL_PROMPT: bool = False
    MAX_THINKING_TOKENS: int = 256


def _path_from_override(value: Any, root: Path) -> Path:
    """Convert a path override to an absolute path under ``root`` if needed."""

    path = Path(value).expanduser()
    if not path.is_absolute():
        path = root / path
    return path


def load_config(root: str | Path, split: str, **overrides: Any) -> Config:
    """Build a :class:`Config` from a project root and dataset split.

    Parameters
    ----------
    root:
        Project root. Relative paths are resolved from the current working
        directory and all derived directories are rooted here.
    split:
        Dataset split name (for example ``train`` or ``public_test``).
    **overrides:
        Optional overrides for any ``Config`` field. Unknown names raise
        ``TypeError`` rather than being silently ignored.
    """

    config_root = Path(overrides.pop("root", root)).expanduser().resolve()
    config_split = overrides.pop("split", split)
    if not isinstance(config_split, str) or not config_split.strip():
        raise ValueError("split must be a non-empty string")

    field_names = {field.name for field in fields(Config)}
    unknown = set(overrides) - field_names
    if unknown:
        names = ", ".join(sorted(unknown))
        raise TypeError(f"unknown Config override(s): {names}")

    values: dict[str, Any] = {
        "root": config_root,
        "split": config_split,
        "model_gipformer_dir": config_root / "artifacts" / "gipformer-zca-lifemate",
        "model_qwen_dir": config_root / "models" / "Qwen3.5-4B",
        "result_dir": config_root / "result",
        "log_dir": config_root / "logs",
    }

    for name, value in overrides.items():
        if name in _PATH_FIELDS:
            values[name] = _path_from_override(value, config_root)
        else:
            values[name] = value

    max_thinking = values.get("MAX_THINKING_TOKENS", 256)
    if isinstance(max_thinking, int) and max_thinking < 0:
        raise ValueError(f"MAX_THINKING_TOKENS must be non-negative, got {max_thinking}")

    return Config(**values)
