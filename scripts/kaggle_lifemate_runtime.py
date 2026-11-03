#!/usr/bin/env python3
"""Kaggle GPU preflight, smoke tests, and full offline public inference."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--qwen-model-dir", type=Path, required=True)
    parser.add_argument("--gipformer-model-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("/kaggle/working/result"))
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def _discover_and_check(args: argparse.Namespace) -> tuple[str, str]:
    import torch

    print("[1/8] Environment")
    print("python:", sys.version.split()[0])
    print("torch:", torch.__version__)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for the Kaggle SLM workflow")
    device_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    print("gpu:", device_name)
    print("vram_gb:", round(props.total_memory / 1024**3, 2))
    print("cuda:", torch.version.cuda)
    dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
    print("dtype:", dtype)

    print("[2/8] Mounted assets")
    dataset_file = args.dataset_root / "public_test" / "public_test.jsonl"
    if not dataset_file.is_file():
        raise FileNotFoundError(dataset_file)
    index_file = args.qwen_model_dir / "model.safetensors.index.json"
    if not index_file.is_file():
        raise FileNotFoundError(index_file)
    index = json.loads(index_file.read_text(encoding="utf-8"))
    shards = sorted(set(index.get("weight_map", {}).values()))
    missing = [name for name in shards if not (args.qwen_model_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing Qwen shard(s): {missing}")
    required_asr = [
        args.gipformer_model_dir / "encoder.int8.onnx",
        args.gipformer_model_dir / "decoder.int8.onnx",
        args.gipformer_model_dir / "joiner.int8.onnx",
        args.gipformer_model_dir / "tokens.txt",
    ]
    missing_asr = [str(path) for path in required_asr if not path.is_file()]
    if missing_asr:
        raise FileNotFoundError(f"Missing Gipformer asset(s): {missing_asr}")
    print("public_samples:", sum(1 for line in dataset_file.open(encoding="utf-8") if line.strip()))
    print("qwen_shards:", shards)
    return "cuda", dtype


def main() -> None:
    args = _args()
    args.source_root = args.source_root.resolve()
    args.dataset_root = args.dataset_root.resolve()
    args.qwen_model_dir = args.qwen_model_dir.resolve()
    args.gipformer_model_dir = args.gipformer_model_dir.resolve()
    args.output_root = args.output_root.resolve()
    args.output_root.mkdir(parents=True, exist_ok=True)
    device, dtype = _discover_and_check(args)

    sys.path.insert(0, str(args.source_root))
    sys.path.insert(0, str(args.dataset_root / "public_test"))
    from scripts.check_parameters import verify

    print("[3/8] Parameter verification")
    parameter_report = verify(args.qwen_model_dir, "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", dtype)
    (args.output_root / "parameter_report.json").write_text(json.dumps(parameter_report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(parameter_report, indent=2))

    print("[4/8] ASR smoke test")
    from src.asr.gipformer_onnx import GipformerASR

    audio_files = sorted((args.dataset_root / "public_test" / "audio").glob("*/*.wav"))
    if not audio_files:
        raise FileNotFoundError("No public_test WAV files found")
    asr = GipformerASR(args.gipformer_model_dir, device="cpu")
    transcript = asr.transcribe_file(audio_files[0])
    print("audio:", audio_files[0], "transcript:", repr(transcript))

    print("[5/8] Qwen load and LLM smoke test")
    from src.agent.qwen_planner import QwenPlanner
    from src.common.config import load_config

    planner = QwenPlanner(args.qwen_model_dir, "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", device=device, dtype=dtype)
    smoke_messages = [
        {"role": "system", "content": "Return one bare JSON object only."},
        {"role": "user", "content": "Không gọi tool. Trả action done."},
    ]
    smoke_output = planner.next_action(smoke_messages, max_new_tokens=32)
    print("llm_output:", smoke_output)
    (args.output_root / "llm_smoke.json").write_text(json.dumps({"output": smoke_output}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("[6/8] One-sample end-to-end smoke test")
    from src.inference.dataset import DatasetLoader
    from src.inference.run import infer

    item = next(DatasetLoader().load("public_test", args.dataset_root))
    cfg = load_config(
        args.source_root,
        "public_test",
        dataset_root=args.dataset_root,
        model_qwen_dir=args.qwen_model_dir,
        model_gipformer_dir=args.gipformer_model_dir,
        device=device,
        dtype=dtype,
        log_dir=args.output_root / "logs",
    )
    sample_result = infer(item, cfg, asr, planner)
    if set(sample_result) != {"id", "tool_calls", "state_hash"}:
        raise AssertionError(f"unexpected sample output fields: {sample_result}")
    if not isinstance(sample_result["state_hash"], str) or len(sample_result["state_hash"]) != 64:
        raise AssertionError("sample state_hash is not a 64-character string")
    (args.output_root / "sample_smoke.json").write_text(json.dumps(sample_result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("sample_result:", sample_result)

    print("[7/8] Full public_test inference")
    del planner, asr
    import gc

    gc.collect()
    import torch

    torch.cuda.empty_cache()
    submission = args.output_root / "submission.jsonl"
    report = args.output_root / "public_test_report.json"
    errors = args.output_root / "inference_errors.json"
    log_dir = args.output_root / "logs"
    command = [
        sys.executable,
        str(args.source_root / "scripts" / "run_public_test.py"),
        "--root",
        str(args.source_root),
        "--dataset-root",
        str(args.dataset_root),
        "--qwen-model-dir",
        str(args.qwen_model_dir),
        "--gipformer-model-dir",
        str(args.gipformer_model_dir),
        "--device",
        device,
        "--dtype",
        dtype,
        "--output",
        str(submission),
        "--report",
        str(report),
        "--errors",
        str(errors),
        "--log-dir",
        str(log_dir),
    ]
    if args.limit is not None:
        command.extend(["--limit", str(args.limit)])
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{args.source_root}:{args.dataset_root / 'public_test'}:{env.get('PYTHONPATH', '')}"
    started = time.monotonic()
    subprocess.run(command, cwd=args.source_root, env=env, check=True)
    print("inference_elapsed_sec:", round(time.monotonic() - started, 2))

    print("[8/8] Independent submission validation")
    validation_report = args.output_root / "submission_validation.json"
    validator_command = [
        sys.executable,
        str(args.source_root / "scripts" / "validate_submission.py"),
        "--dataset-root",
        str(args.dataset_root),
        "--submission",
        str(submission),
        "--report",
        str(validation_report),
    ]
    subprocess.run(validator_command, cwd=args.source_root, env=env, check=True)
    print("SUBMISSION_VALID = true")


if __name__ == "__main__":
    main()
