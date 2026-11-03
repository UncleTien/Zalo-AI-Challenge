import json
import logging
from pathlib import Path

from src.inference.dataset import DatasetLoader


def test_loader_preserves_train_fields_and_skips_bad_json(tmp_path: Path, caplog) -> None:
    split_dir = tmp_path / "train"
    split_dir.mkdir()
    path = split_dir / "train.jsonl"
    path.write_text(
        '{"id":"one","audio":"one.wav","audio_text":"xin chào","label":{}}\n'
        '{bad json\n'
        '{"id":"two","audio":"two.wav","history":[]}\n',
        encoding="utf-8",
    )

    with caplog.at_level(logging.ERROR):
        records = list(DatasetLoader().load("train", tmp_path))

    assert [record["id"] for record in records] == ["one", "two"]
    assert records[0]["audio_text"] == "xin chào"
    assert "Skipping malformed JSON" in caplog.text


def test_validation_split_is_deterministic() -> None:
    records = [{"id": str(index)} for index in range(20)]
    first = DatasetLoader.create_validation_split(records, seed=42)
    second = DatasetLoader.create_validation_split(records, seed=42)
    assert first == second
    assert len(first[0]) + len(first[1]) == len(records)
    assert {item["id"] for item in first[0]}.isdisjoint(item["id"] for item in first[1])
