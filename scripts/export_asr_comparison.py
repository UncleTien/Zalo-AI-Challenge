#!/usr/bin/env python3
"""Compare Gipformer and PhoWhisper on train audio without using labels in inference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation.error_analysis import categorize_asr_errors
from src.asr.gipformer_onnx import GipformerASR
from src.asr.whisper_local import WhisperLocalASR
from src.inference.dataset import DatasetLoader


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--limit", type=int, default=5)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    dataset = args.root / "train+public_test"
    gip = GipformerASR(args.root / "models/gipformer1.5-68M-rnnt")
    pho = WhisperLocalASR(args.root / "models/PhoWhisper-small", device="cpu")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in list(DatasetLoader().load("train", dataset))[: args.limit]:
        path = dataset / "train" / item["audio"]
        gip_text = gip.transcribe_file(path)
        pho_text = pho.transcribe_file(path)
        rows.append({
            "id": item["id"],
            "audio": item["audio"],
            "reference_audio_text": item["audio_text"],
            "gipformer_text": gip_text,
            "phowhisper_text": pho_text,
            "gipformer_cer": categorize_asr_errors(gip_text, item["audio_text"]).cer,
            "phowhisper_cer": categorize_asr_errors(pho_text, item["audio_text"]).cer,
            "gipformer_wer": categorize_asr_errors(gip_text, item["audio_text"]).wer,
            "phowhisper_wer": categorize_asr_errors(pho_text, item["audio_text"]).wer,
        })
    args.output.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "samples": len(rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
