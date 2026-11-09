"""Prepare a leakage-safe Gipformer fine-tuning manifest.

Only ``train/train.jsonl`` is read.  Public/private test data are never
discovered or copied by this script.  The split is deterministic by sample id
so the same manifests can be reproduced on another Linux/CUDA runtime.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _valid_id(sample_id: str, fraction: float, seed: int) -> bool:
    digest = hashlib.sha256(f"{seed}:{sample_id}".encode()).hexdigest()
    bucket = int(digest[:8], 16) / 0xFFFFFFFF
    return bucket < fraction


def prepare(root: Path, out_dir: Path, valid_fraction: float, seed: int) -> dict:
    train_roots = (
        root / "train+public_test" / "train",
        root / "train+public_test" / "train+public_test" / "train",
        root / "train",
    )
    train_root = next((candidate for candidate in train_roots if (candidate / "train.jsonl").is_file()), train_roots[0])
    source = train_root / "train.jsonl"
    audio_root = train_root
    if not source.is_file():
        raise FileNotFoundError(source)
    if not 0 < valid_fraction < 1:
        raise ValueError("valid_fraction must be between 0 and 1")

    rows = []
    for line_no, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        item = json.loads(line)
        sample_id = str(item["id"])
        rel_audio = str(item["audio"])
        audio = (audio_root / rel_audio).resolve()
        if not audio.is_file():
            raise FileNotFoundError(f"{sample_id} line {line_no}: {audio}")
        text = str(item.get("audio_text", "")).strip()
        if not text:
            raise ValueError(f"empty audio_text for {sample_id}")
        rows.append({"id": sample_id, "audio": str(audio), "text": text})

    valid = [r for r in rows if _valid_id(r["id"], valid_fraction, seed)]
    valid_ids = {r["id"] for r in valid}
    train = [r for r in rows if r["id"] not in valid_ids]
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in (("train.jsonl", train), ("valid.jsonl", valid)):
        (out_dir / name).write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in data),
            encoding="utf-8",
        )
    report = {
        "source": str(source),
        "seed": seed,
        "valid_fraction": valid_fraction,
        "train_count": len(train),
        "valid_count": len(valid),
        "total_count": len(rows),
        "public_test_used": False,
        "private_test_used": False,
    }
    (out_dir / "manifest_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--valid-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    out_dir = args.out_dir or (args.root / "result" / "gipformer_finetune_manifests")
    print(json.dumps(prepare(args.root, out_dir, args.valid_fraction, args.seed), indent=2))


if __name__ == "__main__":
    main()
