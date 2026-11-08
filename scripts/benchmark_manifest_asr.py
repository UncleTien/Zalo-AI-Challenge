"""Run one Gipformer ONNX model on a train-only manifest."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation.error_analysis import categorize_asr_errors
from src.asr.gipformer_onnx import GipformerASR


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--quantize", choices=("int8", "fp32"), default="int8")
    p.add_argument("--decoding", choices=("greedy_search", "modified_beam_search"), default="greedy_search")
    args = p.parse_args()
    asr = GipformerASR(args.model_dir, quantize=args.quantize, decoding_method=args.decoding)
    rows = []
    reports = []
    for line in args.manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        text = asr.transcribe_file(item["audio"])
        report = categorize_asr_errors(text, item["text"])
        reports.append(report)
        rows.append({
            "id": item["id"],
            "audio": item["audio"],
            "reference_audio_text": item["text"],
            "asr_text": text,
            "cer": report.cer,
            "wer": report.wer,
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    summary = {
        "samples": len(reports),
        "cer": sum(r.cer for r in reports) / len(reports) if reports else 0.0,
        "wer": sum(r.wer for r in reports) / len(reports) if reports else 0.0,
        "model_dir": str(args.model_dir),
        "quantize": args.quantize,
        "decoding": args.decoding,
        "manifest": str(args.manifest),
    }
    report_path = args.output.with_name(args.output.stem + "_report.json")
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
