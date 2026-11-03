from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("soundfile")

from src.asr.preprocessor import AudioPreprocessor


def test_missing_audio_returns_empty_array(tmp_path: Path) -> None:
    result = AudioPreprocessor().load_and_normalize(tmp_path / "missing.wav")
    assert result.size == 0
