#!/usr/bin/env python3
"""Validation benchmark framework with deterministic split and latency metrics."""

from __future__ import annotations

import argparse
import importlib
import json
import statistics
import time
from pathlib import Path
from typing import Any, Callable, Iterable

try:
    import resource  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - Windows has no stdlib resource module.
    resource = None

from src.inference.dataset import DatasetLoader


def memory_snapshot() -> dict[str, float]:
    """Return process RAM and optional CUDA allocated/reserved memory in MiB."""

    # macOS reports bytes, Linux reports KiB for ru_maxrss.
    if resource is None:
        ram_mib = 0.0
    else:
        rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        ram_mib = rss / (1024 * 1024) if rss > 10_000_000 else rss / 1024
    result = {"ram_peak_mib": round(ram_mib, 3), "vram_peak_mib": 0.0}
    try:
        import torch
        if torch.cuda.is_available():
            result["vram_peak_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 3)
            result["vram_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20, 3)
    except ImportError:
        pass
    return result


def measure_load(factory: Callable[[], Any]) -> dict[str, Any]:
    """Measure a model/component factory and classify OOM without hiding errors."""

    started = time.monotonic()
    try:
        value = factory()
        result = {"load_ms": round((time.monotonic() - started) * 1000, 3), "oom": False, "error": None}
        result.update(memory_snapshot())
        return result
    except Exception as exc:
        is_oom = "out of memory" in str(exc).lower() or exc.__class__.__name__ == "OutOfMemoryError"
        result = {"load_ms": round((time.monotonic() - started) * 1000, 3), "oom": is_oom, "error": f"{type(exc).__name__}: {exc}"}
        result.update(memory_snapshot())
        return result


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    if not 0 <= q <= 100:
        raise ValueError("q must be between 0 and 100")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def run_benchmark(
    items: Iterable[dict[str, Any]],
    infer_fn: Callable[[dict[str, Any]], dict[str, Any]],
    log_path: str | Path | None = None,
    soft_deadline_sec: float = 25.0,
    hard_deadline_sec: float = 29.0,
) -> dict[str, Any]:
    """Run ``infer_fn`` over validation items and return metrics/report."""

    records: list[dict[str, Any]] = []
    for item in items:
        started = time.monotonic()
        error = None
        try:
            result = infer_fn(item)
        except Exception as exc:
            result = {}
            error = f"{type(exc).__name__}: {exc}"
        measured_elapsed_ms = (time.monotonic() - started) * 1000.0
        elapsed_ms = float(result.get("elapsed_ms", measured_elapsed_ms))
        record = {
            "id": item.get("id"),
            "elapsed_ms": round(elapsed_ms, 3),
            "agent_turns": int(result.get("agent_turns", 0)),
            "tool_calls_count": int(result.get("tool_calls_count", len(result.get("tool_calls", [])))),
            "schema_errors": int(result.get("schema_errors", 0)),
            "noop_failures": int(result.get("noop_failures", 0)),
            "parse_retries": int(result.get("parse_retries", 0)),
            "timeout_soft": elapsed_ms / 1000 > soft_deadline_sec,
            "timeout_hard": elapsed_ms / 1000 > hard_deadline_sec,
            "error": error,
        }
        records.append(record)

    latencies = [record["elapsed_ms"] for record in records]
    report = {
        "samples": len(records),
        "latency_ms": {
            "p50": round(percentile(latencies, 50), 3),
            "p95": round(percentile(latencies, 95), 3),
            "p99": round(percentile(latencies, 99), 3),
            "max": round(max(latencies) if latencies else 0.0, 3),
            "mean": round(statistics.fmean(latencies) if latencies else 0.0, 3),
        },
        "runs": records,
        "profiling": {
            **memory_snapshot(),
            "timeout_soft_rate": sum(r["timeout_soft"] for r in records) / len(records) if records else 0.0,
            "timeout_hard_rate": sum(r["timeout_hard"] for r in records) / len(records) if records else 0.0,
            "oom_count": sum(bool(r.get("error") and "out of memory" in r["error"].lower()) for r in records),
        },
    }
    if log_path is not None:
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(json.dumps(record, ensure_ascii=False) for record in records) + ("\n" if records else ""), encoding="utf-8")
    return report


def _load_runner(spec: str) -> Callable[[dict[str, Any]], dict[str, Any]]:
    module_name, separator, function_name = spec.partition(":")
    if not separator:
        raise ValueError("runner must use module:function syntax")
    function = getattr(importlib.import_module(module_name), function_name)
    if not callable(function):
        raise TypeError(f"runner is not callable: {spec}")
    return function


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".", help="Dataset root containing train/train.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--runner", required=True, help="Python callable as module:function")
    parser.add_argument("--output", type=Path, default=Path("result/benchmark.json"))
    parser.add_argument("--log-output", type=Path, default=Path("logs/benchmark.jsonl"))
    parser.add_argument("--soft-deadline", type=float, default=25.0)
    parser.add_argument("--hard-deadline", type=float, default=29.0)
    parser.add_argument("--asr-loader", default=None, help="Optional ASR factory module:function")
    parser.add_argument("--qwen-loader", default=None, help="Optional Qwen factory module:function")
    args = parser.parse_args()
    train, validation = DatasetLoader().load_validation_split(args.root, args.seed, args.validation_fraction)
    del train  # benchmark only the held-out train-derived validation records
    if args.limit is not None:
        validation = validation[: args.limit]
    report = run_benchmark(validation, _load_runner(args.runner), args.log_output, args.soft_deadline, args.hard_deadline)
    if args.asr_loader:
        report.setdefault("loaders", {})["gipformer_asr"] = measure_load(_load_runner(args.asr_loader))
    if args.qwen_loader:
        report.setdefault("loaders", {})["qwen_planner"] = measure_load(_load_runner(args.qwen_loader))
    report["seed"] = args.seed
    report["validation_fraction"] = args.validation_fraction
    report["split"] = "train-derived-validation"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
