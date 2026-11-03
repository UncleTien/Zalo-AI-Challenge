"""Benchmark baseline and fine-tuned Gipformer ONNX models on train validation.

This script deliberately accepts only a train-derived manifest.  It never
loads only train-derived labels and is intended to run after a candidate ONNX
checkpoint has been exported.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation.error_analysis import categorize_asr_errors
from src.asr.gipformer_onnx import GipformerASR


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--baseline-model-dir", type=Path, required=True)
    p.add_argument("--finetuned-model-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    baseline = GipformerASR(args.baseline_model_dir, device="cpu")
    finetuned = GipformerASR(args.finetuned_model_dir, device="cpu")
    rows = []
    for line in args.manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        ref = item["text"]
        base_text = baseline.transcribe_file(item["audio"])
        ft_text = finetuned.transcribe_file(item["audio"])
        base = categorize_asr_errors(base_text, ref)
        ft = categorize_asr_errors(ft_text, ref)
        rows.append({
            "id": item["id"],
            "audio": item["audio"],
            "reference_audio_text": ref,
            "baseline_asr_text": base_text,
            "asr_text_finetuned": ft_text,
            "baseline_cer": base.cer,
            "finetuned_cer": ft.cer,
            "baseline_wer": base.wer,
            "finetuned_wer": ft.wer,
            "improved_cer": ft.cer < base.cer,
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(json.dumps({"samples": len(rows), "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
