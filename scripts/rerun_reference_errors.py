"""Offline diagnostic rerun selected with public reference labels."""

import argparse
import json
import logging
import sys
from pathlib import Path

from scripts.evaluate_challenge import evaluate, read_rows
from scripts.run_public_test import run_public_inference_resumable
from src.agent.ollama_planner import OllamaPlanner
from src.agent.retrieval import ExampleRetriever
from src.asr.gipformer_onnx import GipformerASR
from src.common.config import load_config
from src.inference.dataset import DatasetLoader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("dataset-root", "baseline", "labels", "output-dir"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    dataset = args.dataset_root.resolve()
    split = dataset / "public_test"
    sys.path.insert(0, str(split))
    from zaic_tools.executor import Executor

    executor = Executor(split / "public_test_environment", split / "public_test_tools_catalog.json")
    baseline, labels = read_rows(args.baseline), read_rows(args.labels)
    covered = baseline.keys() & labels.keys()
    selected = {
        key for key in covered
        if evaluate({key: baseline[key]}, {key: labels[key]}, executor)["estimated_score"] < 100
    }
    items = [row for row in DatasetLoader().load("public_test", dataset) if row["id"] in selected]
    if {row["id"] for row in items} != selected:
        raise ValueError("Selected reference IDs missing from the dataset")
    folder = args.output_dir.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / "rerun.jsonl"
    print(f"Selected {len(items)}; retained {len(covered - selected)}; unscored {len(baseline.keys() - labels.keys())}", flush=True)
    cfg = load_config(".", "public_test", dataset_root=dataset, MAX_NEW_TOKENS=256, log_dir=folder / "logs")
    run_public_inference_resumable(
        items, cfg, GipformerASR(cfg.model_gipformer_dir), OllamaPlanner(model="qwen3.5:4b"),
        output, folder / "run_report.json", folder / "errors.json",
        retriever=ExampleRetriever(dataset / "train" / "train.jsonl"),
    )
    rerun = read_rows(output)
    if set(rerun) != selected:
        raise RuntimeError("Rerun is incomplete; see errors.json and rerun with the same output directory")
    old = evaluate(baseline, labels, executor)
    new = evaluate({**baseline, **rerun}, labels, executor)
    comparison = {
        "diagnostic_only": True, "rerun_samples": len(rerun),
        "baseline": old, "after_rerun": new,
        "delta": new["estimated_score"] - old["estimated_score"],
    }
    (folder / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(comparison, indent=2), flush=True)


if __name__ == "__main__":
    main()
