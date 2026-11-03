#!/usr/bin/env python3
"""Independent public submission validator; never reads labels or app state."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

HASH_RE = re.compile(r"^[0-9a-f]{64}$")


def validate_submission(
    dataset_root: Path,
    submission: Path,
    *,
    allow_subset: bool = False,
) -> dict[str, Any]:
    input_path = dataset_root / "public_test" / "public_test.jsonl"
    expected_ids = []
    with input_path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            if raw.strip():
                expected_ids.append(json.loads(raw)["id"])

    rows: list[dict[str, Any]] = []
    parse_errors: list[str] = []
    with submission.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as exc:
                parse_errors.append(f"line {line_number}: {exc}")
                continue
            if not isinstance(row, dict):
                parse_errors.append(f"line {line_number}: row is not an object")
                continue
            rows.append(row)

    ids = [row.get("id") for row in rows]
    duplicate_ids = sorted({value for value in ids if ids.count(value) > 1})
    missing_ids = sorted(set(expected_ids) - set(ids))
    unexpected_ids = sorted(set(ids) - set(expected_ids))
    schema_errors: list[str] = []
    for index, row in enumerate(rows, 1):
        if set(row) != {"id", "tool_calls", "state_hash"}:
            schema_errors.append(f"row {index}: fields must be id/tool_calls/state_hash")
        if not isinstance(row.get("id"), str):
            schema_errors.append(f"row {index}: id must be string")
        calls = row.get("tool_calls")
        if not isinstance(calls, list):
            schema_errors.append(f"row {index}: tool_calls must be list")
        else:
            for call_index, call in enumerate(calls):
                if not isinstance(call, dict) or not isinstance(call.get("name"), str) or not isinstance(call.get("arguments"), dict):
                    schema_errors.append(f"row {index} call {call_index}: invalid tool call")
        state_hash = row.get("state_hash")
        if not isinstance(state_hash, str) or not HASH_RE.fullmatch(state_hash):
            schema_errors.append(f"row {index}: state_hash must be 64 lowercase hex characters")

    # Full challenge validation remains strict by default. During smoke
    # or chunk runs we may intentionally validate only a prefix/subset; in that
    # mode missing IDs are reported but do not make the partial artifact invalid.
    valid = not (parse_errors or schema_errors or duplicate_ids or unexpected_ids)
    if not allow_subset:
        valid = valid and not missing_ids and len(rows) == len(expected_ids)
    return {
        "submission_valid": valid,
        "expected_samples": len(expected_ids),
        "output_samples": len(rows),
        "duplicate_ids": duplicate_ids,
        "missing_ids": missing_ids,
        "unexpected_ids": unexpected_ids,
        "parse_errors": parse_errors,
        "schema_errors": schema_errors,
        "allow_subset": allow_subset,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument(
        "--allow-subset",
        action="store_true",
        help="Validate a partial/chunk submission without requiring every public-test ID",
    )
    args = parser.parse_args()
    report = validate_submission(
        args.dataset_root,
        args.submission,
        allow_subset=args.allow_subset,
    )
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text, encoding="utf-8")
    print(text, end="")
    raise SystemExit(0 if report["submission_valid"] else 1)


if __name__ == "__main__":
    main()
