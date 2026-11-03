import json

from scripts.benchmark import measure_load, percentile, run_benchmark
from src.inference.dataset import DatasetLoader


def test_percentile_and_benchmark_metrics(tmp_path):
    assert percentile([1, 2, 3, 4], 50) == 2.5
    items = [{"id": "a"}, {"id": "b"}]
    report = run_benchmark(items, lambda item: {"elapsed_ms": 10 if item["id"] == "a" else 20, "agent_turns": 1}, tmp_path / "runs.jsonl")
    assert report["samples"] == 2
    assert report["latency_ms"]["p50"] == 15.0
    assert [json.loads(line)["id"] for line in (tmp_path / "runs.jsonl").read_text().splitlines()] == ["a", "b"]


def test_validation_loader_uses_train_only(tmp_path):
    train_dir = tmp_path / "train"
    train_dir.mkdir()
    (train_dir / "train.jsonl").write_text('{"id":"train-1"}\n{"id":"train-2"}\n', encoding="utf-8")
    (tmp_path / "public_test").mkdir()
    (tmp_path / "public_test" / "public_test.jsonl").write_text('{"id":"public"}\n', encoding="utf-8")
    train, validation = DatasetLoader().load_validation_split(tmp_path, seed=1, validation_fraction=0.5)
    assert {item["id"] for item in train + validation} == {"train-1", "train-2"}
    assert all(not item["id"].startswith("public") for item in train + validation)


def test_profiling_records_timeout_and_loader_time():
    report = run_benchmark(
        [{"id": "slow"}],
        lambda item: {"elapsed_ms": 120.0},
        soft_deadline_sec=0.1,
        hard_deadline_sec=0.2,
    )
    assert report["profiling"]["timeout_soft_rate"] == 1.0
    assert report["profiling"]["timeout_hard_rate"] == 0.0
    loaded = measure_load(lambda: object())
    assert loaded["oom"] is False
    assert loaded["load_ms"] >= 0

