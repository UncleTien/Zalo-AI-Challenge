import json

from src.agent.retrieval import ExampleRetriever


def _write_train(path, rows):
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")


def test_retriever_ranks_matching_train_text_and_returns_label(tmp_path):
    train = tmp_path / "train.jsonl"
    _write_train(train, [
        {"id": "train_1", "audio_text": "đặt báo thức lúc bảy giờ", "label": {"tool_calls": [{"name": "alarm.create", "arguments": {"time": "07:00"}}]}},
        {"id": "train_2", "audio_text": "tìm giá vàng hôm nay", "label": {"tool_calls": [{"name": "gold_price.get_price", "arguments": {}}]}},
    ])

    matches = ExampleRetriever(train).retrieve("giúp tôi đặt báo thức lúc bảy giờ")

    assert matches[0]["id"] == "train_1"
    assert matches[0]["tool_calls"][0]["name"] == "alarm.create"


def test_retriever_does_not_guess_for_low_similarity(tmp_path):
    train = tmp_path / "train.jsonl"
    _write_train(train, [{"id": "train_1", "audio_text": "tìm giá vàng", "label": {"tool_calls": []}}])

    assert ExampleRetriever(train).retrieve("mở cửa gara") == []


def test_retriever_ignores_rows_without_audio_text_or_label(tmp_path):
    train = tmp_path / "train.jsonl"
    _write_train(train, [
        {"id": "public_1", "audio_text": "bí mật public", "label": {"tool_calls": [{"name": "x", "arguments": {}}]}},
        {"id": "train_1", "audio_text": "đặt báo thức", "label": {"tool_calls": [{"name": "alarm.create", "arguments": {}}]}},
        {"id": "train_2", "audio_text": "không có nhãn"},
    ])

    ids = [row["id"] for row in ExampleRetriever(train).retrieve("đặt báo thức")]

    assert ids == ["train_1"]
