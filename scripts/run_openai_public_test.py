#!/usr/bin/env python3
"""Run the APIs-track pipeline on public_test using OpenAI as planner.

This is an evaluation-only runner. It never trains on public_test and does not
read private_test. Each sample still uses the existing ASR, ToolEnv and
AgentLoop implementation, so submission semantics remain unchanged.
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from scripts.run_public_test import _dataset_root, run_public_inference_resumable
from src.agent.openai_planner import OpenAIPlanner
from src.asr.gipformer_onnx import GipformerASR
from src.common.config import load_config
from src.inference.dataset import DatasetLoader


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--dataset-root", default=None)
    parser.add_argument("--model-root", type=Path, default=None)
    parser.add_argument("--gipformer-model-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("result/openai_submission.jsonl"))
    parser.add_argument("--report", type=Path, default=Path("result/openai_public_test_report.json"))
    parser.add_argument("--errors", type=Path, default=Path("result/openai_inference_errors.json"))
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--api-model", default="gpt-4o-mini")
    parser.add_argument("--api-timeout", type=float, default=30.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    _load_dotenv(args.env_file)

    root = Path(args.root).resolve()
    dataset_root = _dataset_root(root, args.dataset_root)
    toolenv_root = dataset_root / "public_test"
    if toolenv_root.is_dir():
        import sys
        if str(toolenv_root) not in sys.path:
            sys.path.insert(0, str(toolenv_root))
    model_root = args.model_root.resolve() if args.model_root else None
    gipformer_dir = args.gipformer_model_dir or (model_root / "gipformer1.5-68M-rnnt" if model_root else None)
    overrides = {"device": args.device, "dtype": "float32", "dataset_root": dataset_root}
    if gipformer_dir is not None:
        overrides["model_gipformer_dir"] = gipformer_dir
    cfg = load_config(root, "public_test", **overrides)
    items = list(DatasetLoader().load("public_test", dataset_root))
    if args.limit is not None:
        if args.limit <= 0:
            parser.error("--limit must be positive")
        items = items[: args.limit]

    asr = GipformerASR(cfg.model_gipformer_dir, device=args.device)
    planner = OpenAIPlanner(model=args.api_model, timeout_sec=args.api_timeout)
    report = run_public_inference_resumable(
        items, cfg, asr, planner, args.output, args.report, args.errors, resume=not args.no_resume
    )
    print(report)


if __name__ == "__main__":
    main()
