#!/usr/bin/env python3
"""Merge disjoint Kaggle shard JSONL files in public-test order.

This utility never invents rows: it fails if a shard is malformed, IDs overlap,
or any public-test ID is missing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("inputs", nargs="+", type=Path)
    args = parser.parse_args()
    expected = []
    source = args.dataset_root / "public_test" / "public_test.jsonl"
    with source.open(encoding="utf-8") as handle:
        expected = [json.loads(line)["id"] for line in handle if line.strip()]
    rows = {}
    for path in args.inputs:
        with path.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                row = json.loads(line)
                sample_id = row.get("id")
                if sample_id in rows:
                    raise SystemExit(f"duplicate id {sample_id!r} ({path}:{line_no})")
                rows[sample_id] = row
    missing = [sample_id for sample_id in expected if sample_id not in rows]
    unexpected = sorted(set(rows) - set(expected))
    if missing or unexpected:
        raise SystemExit(f"incomplete merge: missing={len(missing)} unexpected={len(unexpected)}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as handle:
        for sample_id in expected:
            handle.write(json.dumps(rows[sample_id], ensure_ascii=False, separators=(",", ":")) + "\n")
    print(json.dumps({"merged": len(expected), "output": str(args.output)}))


if __name__ == "__main__":
    main()
