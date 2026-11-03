#!/usr/bin/env python3
"""Verify model parameter counts from local model files, never UI metadata."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def qwen_parameter_count(model_dir: Path) -> int:
    index = model_dir / "model.safetensors.index.json"
    if not index.is_file():
        raise FileNotFoundError(f"missing safetensors index: {index}")
    data = json.loads(index.read_text(encoding="utf-8"))
    shards = sorted(set(data.get("weight_map", {}).values()))
    missing = [name for name in shards if not (model_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"missing Qwen shard(s): {', '.join(missing)}")
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise RuntimeError(
            "safetensors is required to inspect model shards; install requirements.lock first"
        ) from exc
    total = 0
    for name in shards:
        try:
            with safe_open(str(model_dir / name), framework="pt", device="cpu") as handle:
                for key in handle.keys():
                    shape = handle.get_slice(key).get_shape()
                    count = 1
                    for dimension in shape:
                        count *= dimension
                    total += count
        except Exception as exc:
            raise RuntimeError(f"unable to read safetensors shard {name}: {exc}") from exc
    return total


def verify(model_dir: Path, revision: str, dtype: str, gipformer_parameters: int = 68_000_000) -> dict:
    if gipformer_parameters < 0:
        raise ValueError("gipformer_parameters must be non-negative")
    count = qwen_parameter_count(model_dir)
    system_count = count + gipformer_parameters
    result = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "revision": revision,
        "dtype": dtype,
        "qwen_parameters": count,
        "gipformer_parameters": gipformer_parameters,
        "system_parameters": system_count,
        "qwen_lt_5b": count < 5_000_000_000,
        "system_lt_6b": system_count < 6_000_000_000,
    }
    if not result["qwen_lt_5b"] or not result["system_lt_6b"]:
        raise ValueError(f"parameter limit failed: {result}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("models/Qwen3.5-4B"))
    parser.add_argument("--revision", required=True)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--gipformer-params", type=int, default=68_000_000)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    result = verify(args.model_dir, args.revision, args.dtype, args.gipformer_params)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
