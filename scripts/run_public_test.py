#!/usr/bin/env python3
"""Run inference-only on public_test and write competition submission JSONL."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

from scripts.benchmark import percentile
from src.agent.qwen_planner import QwenPlanner
from src.agent.ollama_planner import OllamaPlanner
from src.agent.retrieval import ExampleRetriever
from src.asr.gipformer_onnx import GipformerASR
from src.asr.whisper_local import WhisperLocalASR, HybridASR
from src.common.config import load_config
from src.inference.dataset import DatasetLoader
from src.inference.result_builder import ResultBuilder
from src.inference.run import infer


LOGGER = logging.getLogger(__name__)


def _dataset_root(root: Path, explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).resolve()
    if (root / "public_test" / "public_test.jsonl").is_file():
        return root
    bundled = root / "train+public_test"
    if (bundled / "public_test" / "public_test.jsonl").is_file():
        return bundled
    raise FileNotFoundError("public_test/public_test.jsonl not found")


def _evaluation_item(item: dict[str, Any]) -> dict[str, Any]:
    """Copy a public sample and remove train-only supervision fields."""

    clean = dict(item)
    clean.pop("audio_text", None)
    clean.pop("label", None)
    return clean


def run_public_inference(
    items: list[dict[str, Any]],
    cfg: Any,
    asr: Any,
    planner: Any,
    output_path: str | Path,
    report_path: str | Path | None = None,
    retriever: Any | None = None,
) -> dict[str, Any]:
    """Run public samples without feeding outputs/metrics back into config."""

    results: list[dict[str, Any]] = []
    latencies: list[float] = []
    for raw_item in items:
        item = _evaluation_item(raw_item)
        started = time.monotonic()
        result = infer(item, cfg, asr, planner, retriever=retriever)
        elapsed_ms = (time.monotonic() - started) * 1000.0
        latencies.append(elapsed_ms)
        results.append(result)

    ResultBuilder().write_submission(results, output_path)
    report = {
        "split": "public_test",
        "samples": len(results),
        "latency_ms": {
            "p50": percentile(latencies, 50),
            "p95": percentile(latencies, 95),
            "p99": percentile(latencies, 99),
            "max": max(latencies) if latencies else 0.0,
        },
        "submission": str(output_path),
    }
    if report_path is not None:
        path = Path(report_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def _load_existing_submission(path: Path) -> dict[str, dict[str, Any]]:
    """Load valid-looking prior lines for resumable execution."""
    if not path.is_file():
        return {}
    existing: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            try:
                row = json.loads(raw)
                sample_id = row.get("id")
                valid = (
                    isinstance(sample_id, str)
                    and set(row) == {"id", "tool_calls", "state_hash"}
                    and isinstance(row.get("tool_calls"), list)
                    and isinstance(row.get("state_hash"), str)
                    and len(row["state_hash"]) == 64
                )
                if valid and sample_id not in existing:
                    existing[sample_id] = row
            except (json.JSONDecodeError, AttributeError):
                LOGGER.warning("Ignoring malformed resume line=%d path=%s", line_number, path)
    return existing


def run_public_inference_resumable(
    items: list[dict[str, Any]],
    cfg: Any,
    asr: Any,
    planner: Any,
    output_path: str | Path,
    report_path: str | Path,
    errors_path: str | Path,
    resume: bool = True,
    retriever: Any | None = None,
) -> dict[str, Any]:
    """Run public inference with per-sample progress and resumable output."""
    output = Path(output_path)
    completed = _load_existing_submission(output) if resume else {}
    results: dict[str, dict[str, Any]] = dict(completed)
    errors: list[dict[str, Any]] = []
    latencies: list[float] = []
    started_all = time.monotonic()
    input_ids = [str(item.get("id", "")) for item in items]

    for index, raw_item in enumerate(items, 1):
        sample_id = str(raw_item.get("id", ""))
        if sample_id in results:
            LOGGER.info("[%d/%d] resume skip id=%s", index, len(items), sample_id)
            continue
        item = _evaluation_item(raw_item)
        started = time.monotonic()
        try:
            result = infer(item, cfg, asr, planner, retriever=retriever)
            if (
                set(result) != {"id", "tool_calls", "state_hash"}
                or result.get("id") != sample_id
                or not isinstance(result.get("tool_calls"), list)
                or not isinstance(result.get("state_hash"), str)
            ):
                errors.append({"id": sample_id, "stage": "result_contract", "error": "infer returned invalid public line"})
            else:
                results[sample_id] = result
        except Exception as exc:  # keep processing independent samples
            errors.append({"id": sample_id, "stage": "infer", "error": repr(exc)})
            LOGGER.exception("[%d/%d] failed id=%s", index, len(items), sample_id)
        elapsed_ms = (time.monotonic() - started) * 1000.0
        latencies.append(elapsed_ms)
        ordered = [results[sid] for sid in input_ids if sid in results]
        ResultBuilder().write_submission(ordered, output)
        LOGGER.info("[%d/%d] id=%s elapsed_ms=%.1f", index, len(items), sample_id, elapsed_ms)

    ordered_results = [results[sid] for sid in input_ids if sid in results]
    ResultBuilder().write_submission(ordered_results, output)
    errors_file = Path(errors_path)
    errors_file.parent.mkdir(parents=True, exist_ok=True)
    errors_file.write_text(json.dumps(errors, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    duplicate_input_ids = len(input_ids) - len(set(input_ids))
    report = {
        "split": "public_test",
        "samples": len(items),
        "successful_samples": len(ordered_results),
        "error_samples": len(errors),
        "missing_output_samples": len(items) - len(ordered_results),
        "duplicate_input_ids": duplicate_input_ids,
        "total_elapsed_ms": (time.monotonic() - started_all) * 1000.0,
        "latency_ms": {
            "p50": percentile(latencies, 50),
            "p95": percentile(latencies, 95),
            "p99": percentile(latencies, 99),
            "max": max(latencies) if latencies else 0.0,
        },
        "submission": str(output),
        "errors": str(errors_file),
        "resumed": bool(resume),
    }
    report_file = Path(report_path)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--output", type=Path, default=Path("result/public_submission.jsonl"))
    parser.add_argument("--report", type=Path, default=Path("result/public_test_report.json"))
    parser.add_argument("--errors", type=Path, default=Path("result/inference_errors.json"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=0,
                        help="Zero-based index of the first public sample to process")
    parser.add_argument("--stride", type=int, default=1,
                        help="Process every Nth sample after start-index (for sharding)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--asr-threads", type=int, default=4)
    parser.add_argument("--asr-quantize", choices=("int8", "fp32"), default="int8")
    parser.add_argument("--asr-decoding", choices=("greedy_search", "modified_beam_search"), default="greedy_search")
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--model-root", type=Path, default=None)
    parser.add_argument("--qwen-model-dir", type=Path, default=None)
    parser.add_argument("--planner", choices=("qwen", "ollama"), default="qwen")
    parser.add_argument("--ollama-model", default="qwen2.5:3b")
    parser.add_argument("--state-first", action="store_true", help="Enable the state-first Ollama prompt")
    parser.add_argument("--compact-tools", action="store_true", help="Use compact tool schemas")
    parser.add_argument("--max-agent-turns", type=int, default=None)
    parser.add_argument("--max-tool-calls", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--gipformer-model-dir", type=Path, default=None)
    parser.add_argument(
        "--whisper-model-dir",
        type=Path,
        default=None,
        help="Optional local Whisper checkpoint for offline ASR second-pass",
    )
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    root = Path(args.root).resolve()
    dataset_root = _dataset_root(root, args.dataset_root)
    # The competition package is bundled inside public_test/ and is not
    # installed as a site package in the runtime. Make it importable for every
    # worker regardless of the caller's PYTHONPATH.
    toolenv_root = dataset_root / "public_test"
    if toolenv_root.is_dir() and str(toolenv_root) not in sys.path:
        sys.path.insert(0, str(toolenv_root))
    model_root = args.model_root.resolve() if args.model_root else None
    qwen_dir = args.qwen_model_dir or (model_root / "Qwen3.5-4B" if model_root else None)
    gipformer_dir = args.gipformer_model_dir or (model_root / "gipformer1.5-68M-rnnt" if model_root else None)
    config_overrides: dict[str, Any] = {
        "device": args.device,
        "dtype": args.dtype,
        "dataset_root": dataset_root,
        "COMPACT_TOOL_PROMPT": args.compact_tools,
    }
    if qwen_dir is not None:
        config_overrides["model_qwen_dir"] = qwen_dir
    if gipformer_dir is not None:
        config_overrides["model_gipformer_dir"] = gipformer_dir
    if args.log_dir is not None:
        config_overrides["log_dir"] = args.log_dir
    if args.max_agent_turns is not None:
        config_overrides["MAX_AGENT_TURNS"] = args.max_agent_turns
    if args.max_tool_calls is not None:
        config_overrides["MAX_TOOL_CALLS"] = args.max_tool_calls
    if args.max_new_tokens is not None:
        config_overrides["MAX_NEW_TOKENS"] = args.max_new_tokens
    cfg = load_config(root, "public_test", **config_overrides)
    items = list(DatasetLoader().load("public_test", dataset_root))
    if args.start_index < 0:
        parser.error("--start-index must be non-negative")
    if args.stride <= 0:
        parser.error("--stride must be a positive integer")
    if args.limit is not None:
        if args.limit <= 0:
            parser.error("--limit must be a positive integer")
        items = items[: args.limit]
    items = items[args.start_index :: args.stride]

    gipformer_asr = GipformerASR(
        cfg.model_gipformer_dir, device=args.device, num_threads=args.asr_threads,
        quantize=args.asr_quantize, decoding_method=args.asr_decoding,
    )
    whisper_asr = None
    if args.whisper_model_dir is not None:
        whisper_asr = WhisperLocalASR(args.whisper_model_dir, device=args.device, dtype=args.dtype)
    asr = HybridASR(gipformer_asr, whisper_asr)
    train_path = dataset_root / "train" / "train.jsonl"
    retriever = ExampleRetriever(train_path) if train_path.is_file() else None
    if args.planner == "ollama":
        planner = OllamaPlanner(model=args.ollama_model, state_first=args.state_first)
    else:
        planner = QwenPlanner(cfg.model_qwen_dir, cfg.QWEN_REVISION, device=args.device, dtype=args.dtype, seed=cfg.seed)
    report = run_public_inference_resumable(
        items, cfg, asr, planner, args.output, args.report, args.errors,
        resume=not args.no_resume, retriever=retriever
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
