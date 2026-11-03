#!/usr/bin/env python3
"""Audit ASR-vs-reference examples and flag risky semantic mismatches."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path


NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
NUMBER_WORD_RE = re.compile(
    r"\b(?:không|một|hai|ba|bốn|tư|năm|lăm|sáu|bảy|tám|chín|mười|trăm|nghìn|ngàn|triệu|tỷ)\b",
    re.I,
)
TIME_RE = re.compile(r"\b\d{1,2}(?::\d{2}|\s*(?:giờ|h))\b|\b(?:mai|ngày mai|hôm nay|tối nay)\b", re.I)
MONEY_RE = re.compile(r"\b(?:tiền|giá|đồng|nghìn|ngàn|triệu|vnd|vnđ|k)\b", re.I)


def entity_signature(text: str) -> dict[str, list[str]]:
    return {
        "numbers": NUMBER_RE.findall(text),
        "number_words": [x.lower() for x in NUMBER_WORD_RE.findall(text)],
        "time_markers": [x.lower() for x in TIME_RE.findall(text)],
        "money_markers": [x.lower() for x in MONEY_RE.findall(text)],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--flags", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    flagged = []
    reasons = Counter()
    for row in rows:
        reference = row.get("reference_audio_text", "")
        prediction = row.get("asr_text", "")
        ref_sig = entity_signature(reference)
        pred_sig = entity_signature(prediction)
        row_reasons = []
        if set(ref_sig["numbers"]) != set(pred_sig["numbers"]):
            row_reasons.append("numeric_digit_mismatch")
        if len(ref_sig["number_words"]) != len(pred_sig["number_words"]):
            row_reasons.append("spoken_number_mismatch")
        if bool(ref_sig["time_markers"]) and not pred_sig["time_markers"]:
            row_reasons.append("time_marker_lost")
        if bool(ref_sig["money_markers"]) and not pred_sig["money_markers"]:
            row_reasons.append("money_marker_lost")
        cer = float(row.get("comparison", {}).get("cer", 0.0))
        wer = float(row.get("comparison", {}).get("wer", 0.0))
        if cer >= 0.25 or wer >= 0.50:
            row_reasons.append("high_edit_error")
        if row_reasons:
            flagged.append({
                "id": row.get("id"),
                "audio": row.get("audio"),
                "reference_audio_text": reference,
                "asr_text": prediction,
                "cer": cer,
                "wer": wer,
                "reasons": row_reasons,
                "reference_entities": ref_sig,
                "asr_entities": pred_sig,
            })
            reasons.update(row_reasons)
    flagged.sort(key=lambda item: (item["cer"], item["wer"]), reverse=True)
    report = {
        "input": str(args.input),
        "samples": len(rows),
        "flagged_samples": len(flagged),
        "flag_rate": len(flagged) / len(rows) if rows else 0.0,
        "reason_counts": dict(reasons),
        "recommendation": "Inspect flagged audio before relying on ASR for critical tool calls.",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with args.flags.open("w", encoding="utf-8") as handle:
        for item in flagged:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
