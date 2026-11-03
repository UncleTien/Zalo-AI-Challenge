#!/usr/bin/env python3
"""Benchmark Gipformer ASR against train ``audio_text`` gold transcripts."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from evaluation.error_analysis import categorize_asr_errors
from src.asr.gipformer_onnx import GipformerASR
from src.common.config import load_config
from src.inference.dataset import DatasetLoader


def _aggregate(reports: list) -> dict:
    if not reports:
        return {"samples": 0, "cer": 0.0, "wer": 0.0, "category_rates": {}}
    keys = reports[0].categories
    return {
        "samples": len(reports),
        "cer": sum(report.cer for report in reports) / len(reports),
        "wer": sum(report.wer for report in reports) / len(reports),
        "category_rates": {
            key: sum(report.categories[key] for report in reports) / len(reports)
            for key in keys
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".", help="Project root containing the dataset split directories")
    parser.add_argument(
        "--dataset-root",
        default=None,
        help="Optional dataset root; defaults to <root> or <root>/train+public_test",
    )
    parser.add_argument("--output", type=Path, default=Path("result/train_asr_report.json"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--quantize", choices=("int8", "fp32"), default="int8")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    config = load_config(args.root, "train")
    asr = GipformerASR(config.model_gipformer_dir, quantize=args.quantize)
    dataset_root = Path(args.dataset_root) if args.dataset_root else config.root
    if not (dataset_root / "train" / "train.jsonl").is_file():
        bundled_root = config.root / "train+public_test"
        if (bundled_root / "train" / "train.jsonl").is_file():
            dataset_root = bundled_root
    dataset_root = dataset_root.resolve()
    reports = []
    loader = DatasetLoader()
    for index, item in enumerate(loader.load("train", dataset_root)):
        if args.limit is not None and index >= args.limit:
            break
        gold = item.get("audio_text")
        if not isinstance(gold, str):
            logging.warning("Skipping item without audio_text: %s", item.get("id"))
            continue
        audio_path = dataset_root / "train" / item["audio"]
        predicted = asr.transcribe_file(audio_path)
        reports.append(categorize_asr_errors(predicted, gold))

    report = {
        "mode": "Full-ASR",
        "gold_baseline": "audio_text",
        "metrics": _aggregate(reports),
        "gold_transcript_baseline": {
            "samples": len(reports),
            "cer": 0.0,
            "wer": 0.0,
        },
        "model_dir": str(config.model_gipformer_dir),
        "quantize": args.quantize,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
