#!/usr/bin/env python3
"""Export human-readable ASR examples with lightweight Python parsing.

This is a diagnostic artifact only: it uses the train split's ``audio_text``
as a reference and never writes labels into public-test submissions.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

from evaluation.error_analysis import categorize_asr_errors
from src.asr.gipformer_onnx import GipformerASR, normalize_transcript
from src.common.config import load_config
from src.inference.dataset import DatasetLoader


NUMBER_RE = re.compile(r"(?<!\w)(?:\d+(?:[.,]\d+)?)(?!\w)")
TIME_RE = re.compile(r"\b\d{1,2}(?::\d{2}|[hH](?:\d{1,2})?)\b")
DATE_RE = re.compile(r"\b\d{1,4}[/-]\d{1,2}(?:[/-]\d{1,4})?\b")
VI_NUMBER_WORD_RE = re.compile(
    r"\b(?:không|một|hai|ba|bốn|tư|năm|lăm|sáu|bảy|tám|chín|mười|trăm|nghìn|ngàn|triệu|tỷ)\b",
    re.IGNORECASE,
)


def parse_text(text: str) -> dict[str, Any]:
    """Extract simple, auditable fields without changing the transcript."""

    normalized = normalize_transcript(text)
    return {
        "normalized": normalized,
        "char_count": len(normalized),
        "word_count": len(normalized.split()),
        "numbers": NUMBER_RE.findall(normalized),
        "number_words": VI_NUMBER_WORD_RE.findall(normalized),
        "times": TIME_RE.findall(normalized),
        "dates": DATE_RE.findall(normalized),
        "is_empty": not bool(normalized),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("result/asr_examples.jsonl"))
    args = parser.parse_args()
    if args.limit <= 0:
        raise SystemExit("--limit must be positive")

    cfg = load_config(args.root, "train")
    dataset_root = args.dataset_root or cfg.root
    if not (dataset_root / "train" / "train.jsonl").is_file():
        dataset_root = cfg.root / "train+public_test"
    model_dir = args.model_dir or cfg.model_gipformer_dir
    asr = GipformerASR(model_dir, quantize="int8")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    loader = DatasetLoader()
    count = 0
    with args.output.open("w", encoding="utf-8") as handle:
        for item in loader.load("train", dataset_root):
            if count >= args.limit:
                break
            audio = item.get("audio")
            gold = item.get("audio_text")
            if not isinstance(audio, str) or not isinstance(gold, str):
                continue
            audio_path = dataset_root / "train" / audio
            try:
                import soundfile as sf

                audio_info = sf.info(audio_path)
                audio_meta = {
                    "sample_rate_hz": audio_info.samplerate,
                    "channels": audio_info.channels,
                    "frames": audio_info.frames,
                    "duration_sec": round(audio_info.frames / audio_info.samplerate, 3),
                }
            except Exception as exc:
                audio_meta = {"error": str(exc)}
            started = time.perf_counter()
            predicted = asr.transcribe_file(audio_path)
            asr_latency_ms = round((time.perf_counter() - started) * 1000, 2)
            metrics = categorize_asr_errors(predicted, gold)
            row = {
                "id": item.get("id"),
                "audio": audio,
                "audio_exists": audio_path.is_file(),
                "audio_metadata": audio_meta,
                "reference_audio_text": gold,
                "asr_text": predicted,
                "asr_latency_ms": asr_latency_ms,
                "reference_parsed": parse_text(gold),
                "asr_parsed": parse_text(predicted),
                "comparison": {
                    "cer": metrics.cer,
                    "wer": metrics.wer,
                    "categories": metrics.categories,
                },
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    print(json.dumps({"output": str(args.output), "samples": count}, ensure_ascii=False))


if __name__ == "__main__":
    main()
