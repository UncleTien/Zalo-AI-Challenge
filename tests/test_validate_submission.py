import json

from scripts.validate_submission import validate_submission


def test_validator_accepts_complete_submission(tmp_path):
    data = tmp_path / "data" / "public_test"
    data.mkdir(parents=True)
    (data / "public_test.jsonl").write_text('{"id":"a"}\n{"id":"b"}\n', encoding="utf-8")
    submission = tmp_path / "submission.jsonl"
    submission.write_text(
        "\n".join(
            [
                json.dumps({"id": "a", "tool_calls": [], "state_hash": "a" * 64}),
                json.dumps({"id": "b", "tool_calls": [], "state_hash": "b" * 64}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    report = validate_submission(tmp_path / "data", submission)
    assert report["submission_valid"] is True


def test_validator_rejects_missing_or_malformed_rows(tmp_path):
    data = tmp_path / "data" / "public_test"
    data.mkdir(parents=True)
    (data / "public_test.jsonl").write_text('{"id":"a"}\n{"id":"b"}\n', encoding="utf-8")
    submission = tmp_path / "submission.jsonl"
    submission.write_text('{"id":"a","tool_calls":[],"state_hash":"bad"}\n', encoding="utf-8")
    report = validate_submission(tmp_path / "data", submission)
    assert report["submission_valid"] is False
    assert report["missing_ids"] == ["b"]
