#!/usr/bin/env python3
"""Compare baseline and ReAct on a deterministic train-only validation split."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.scorer import InternalScorer, percentile
from src.agent.qwen_planner import QwenPlanner
from src.asr.gipformer_onnx import GipformerASR
from src.common.config import load_config
from src.inference.dataset import DatasetLoader
from src.inference.run import infer


def load_validation_split(root: Path, split: str = "train", n_samples: int | None = None, seed: int = 42) -> list[dict[str, Any]]:
    if split != "train":
        raise ValueError("validation split must be derived from train only")
    _, validation = DatasetLoader().load_validation_split(root, seed=seed, validation_fraction=0.1)
    if n_samples is not None:
        if n_samples <= 0:
            raise ValueError("n_samples must be positive")
        validation = validation[:n_samples]
    return validation


def run_mode(items: list[dict[str, Any]], cfg: Any, mode: bool, asr: Any = None, planner: Any = None) -> list[dict[str, Any]]:
    mode_cfg = replace(cfg, ENABLE_REACT=mode)
    if asr is None:
        asr = GipformerASR(mode_cfg.model_gipformer_dir, device=mode_cfg.device)
    if planner is None:
        planner = QwenPlanner(mode_cfg.model_qwen_dir, mode_cfg.QWEN_REVISION, device=mode_cfg.device, dtype=mode_cfg.dtype, seed=mode_cfg.seed)
    predictions: list[dict[str, Any]] = []
    for item in items:
        started = time.monotonic()
        prediction = infer(item, mode_cfg, asr, planner)
        prediction = dict(prediction)
        prediction["elapsed_ms"] = (time.monotonic() - started) * 1000.0
        predictions.append(prediction)
    return predictions


def compute_metrics(predictions: list[dict[str, Any]], labels: list[dict[str, Any]]) -> dict[str, Any]:
    score = InternalScorer().score_split(predictions, labels).to_dict()
    latencies = [float(item.get("elapsed_ms", 0.0)) for item in predictions]
    score.update({
        "tool_call_f1": score.pop("avg_f1"),
        "empty_tool_calls_rate": sum(not (item.get("tool_calls") or []) for item in predictions) / len(predictions) if predictions else 0.0,
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
    })
    return score


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("train+public_test"))
    parser.add_argument("--n-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--output", type=Path, default=Path("result/baseline_react_comparison.json"))
    args = parser.parse_args()
    root = args.root.resolve()
    items = load_validation_split(root, split="train", n_samples=args.n_samples, seed=args.seed)
    labels = [{"id": item["id"], **(item.get("label") or {})} for item in items]
    cfg = load_config(root, "train", device=args.device, dtype=args.dtype, dataset_root=root)
    asr = GipformerASR(cfg.model_gipformer_dir, device=args.device)
    planner = QwenPlanner(cfg.model_qwen_dir, cfg.QWEN_REVISION, device=args.device, dtype=args.dtype, seed=args.seed)
    baseline_predictions = run_mode(items, cfg, False, asr, planner)
    react_predictions = run_mode(items, cfg, True, asr, planner)
    multi_indices = [i for i, label in enumerate(labels) if len(label.get("tool_calls") or []) >= 2]
    def subset(values):
        return [values[i] for i in multi_indices]
    baseline = compute_metrics(baseline_predictions, labels)
    react = compute_metrics(react_predictions, labels)
    baseline_multi = compute_metrics(subset(baseline_predictions), subset(labels)) if multi_indices else {}
    react_multi = compute_metrics(subset(react_predictions), subset(labels)) if multi_indices else {}
    keys = sorted(set(baseline) & set(react))
    diff = {key: react[key] - baseline[key] for key in keys if isinstance(react[key], (int, float)) and isinstance(baseline[key], (int, float))}
    report = {
        "metadata": {"split": "train_validation", "seed": args.seed, "samples": len(items), "multi_step_samples": len(multi_indices)},
        "baseline": {**baseline, "multi_step": baseline_multi},
        "react": {**react, "multi_step": react_multi},
        "diff": diff,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
