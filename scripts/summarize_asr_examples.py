#!/usr/bin/env python3
"""Summarize an ASR examples JSONL diagnostic export."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    cers = [float(row["comparison"]["cer"]) for row in rows]
    wers = [float(row["comparison"]["wer"]) for row in rows]
    empty = sum(bool(row["asr_parsed"]["is_empty"]) for row in rows)
    categories = Counter(
        key
        for row in rows
        for key, value in row["comparison"]["categories"].items()
        if value
    )
    report = {
        "input": str(args.input),
        "samples": len(rows),
        "empty_asr": empty,
        "mean_cer": sum(cers) / len(cers) if cers else 0.0,
        "mean_wer": sum(wers) / len(wers) if wers else 0.0,
        "max_cer": max(cers, default=0.0),
        "max_wer": max(wers, default=0.0),
        "error_category_counts": dict(categories),
        "latency_ms": {
            "mean": sum(float(row["asr_latency_ms"]) for row in rows) / len(rows) if rows else 0.0,
            "max": max((float(row["asr_latency_ms"]) for row in rows), default=0.0),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
