from pathlib import Path

from src.asr.gipformer_onnx import HistoryBuilder


class FakeASR:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def transcribe_file(self, path: str | Path) -> str:
        self.calls.append(str(path))
        if Path(path).name == "current.wav":
            return "Làm lại việc đó"
        return f"transcript:{Path(path).name}"


def test_gold_mode_uses_audio_text_without_asr() -> None:
    asr = FakeASR()
    builder = HistoryBuilder(asr, audio_root="dataset/train")
    turns = builder.build(
        {
            "id": "sample",
            "audio": "audio/current.wav",
            "audio_text": "Yêu cầu hiện tại",
            "history": [{"role": "user", "audio": "audio/old.wav", "audio_text": "Lịch cũ"}],
        },
        use_gold=True,
    )
    assert builder.last_transcript == "Yêu cầu hiện tại"
    assert turns == [{"role": "user", "content": "Lịch cũ"}]
    assert asr.calls == []


def test_history_audio_is_lazy_when_no_reference() -> None:
    asr = FakeASR()
    builder = HistoryBuilder(asr)
    turns = builder.build(
        {
            "id": "sample",
            "audio": "no_ref.wav",
            "audio_text": "Bật đèn phòng khách",
            "history": [{"role": "user", "audio": "old.wav"}],
        }
    )
    assert turns == [{"role": "user", "content": "[audio history omitted]"}]
    assert asr.calls == ["no_ref.wav"]


def test_reference_transcribes_history_and_does_not_replay_tools() -> None:
    asr = FakeASR()
    builder = HistoryBuilder(asr)
    turns = builder.build(
        {
            "id": "sample",
            "audio": "current.wav",
            "audio_text": "Làm lại việc đó",
            "history": [
                {"role": "user", "audio": "old.wav"},
                {
                    "role": "assistant",
                    "text": "Đã xong",
                    "tool_calls": [{"name": "calendar.create_event", "arguments": {}}],
                    "tool_results": [{"ok": True}],
                },
            ],
        }
    )
    assert asr.calls == ["current.wav", "old.wav"]
    assert turns[0]["content"] == "transcript:old.wav"
    assert turns[1]["tool_calls"][0]["name"] == "calendar.create_event"


def test_current_transcript_ablation_keeps_same_history() -> None:
    item = {
        "audio": "current.wav",
        "history": [{"role": "user", "audio": "old.wav", "audio_text": "Gold history"}],
    }
    baseline = HistoryBuilder(FakeASR())
    ablation = HistoryBuilder(FakeASR())
    assert ablation.build(item, current_transcript="Bật đèn") == baseline.build(item)
    assert ablation.last_transcript == "Bật đèn"
