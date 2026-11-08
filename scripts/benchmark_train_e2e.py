"""Compare transcript and planner variants on identical held-out train IDs."""

import argparse
from dataclasses import replace
import json
import logging
import random
import sys
import time
from pathlib import Path

from scripts.evaluate_challenge import evaluate, read_rows
from src.agent.ollama_planner import OllamaPlanner
from src.agent.retrieval import ExampleRetriever
from src.asr.gipformer_onnx import GipformerASR
from src.common.config import load_config
from src.inference.run import infer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--goal-ab", action="store_true", help="Compare goal tracking with router disabled")
    parser.add_argument("--compact-ab", action="store_true", help="Compare full and compact tool schemas on audio")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    split = args.dataset_root.resolve() / "train"
    sys.path.insert(0, str(split))
    from zaic_tools.executor import Executor

    source = split / "train.jsonl"
    rows = [row for row in read_rows(source).values()
            if row.get("audio_text") and isinstance((row.get("label") or {}).get("tool_calls"), list)]
    if not 1 <= args.samples <= len(rows):
        parser.error("--samples must be between 1 and the number of eligible train rows")
    rows = random.Random(args.seed).sample(rows, args.samples)
    executor = Executor(split / "train_environment", split / "train_tools_catalog.json")
    labels = {}
    for row in rows:
        session = executor.open(row["id"])
        calls = row["label"]["tool_calls"]
        for call in calls:
            if session.call(call["name"], call["arguments"]).get("ok") is False:
                raise ValueError(f"Invalid train reference call for {row['id']}")
        labels[row["id"]] = {"tool_calls": calls, "state_hash": session.get_state_hash()}

    retriever = ExampleRetriever(source, exclude_ids=labels.keys())
    cfg = load_config(".", "train", dataset_root=split.parent, MAX_NEW_TOKENS=256,
                      ENABLE_TOOL_ROUTER=not args.goal_ab,
                      log_dir=args.output.parent / "train_e2e_logs")
    int8 = GipformerASR(cfg.model_gipformer_dir)
    results = {"ids": list(labels), "variants": {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    variants = [
        ("gold_baseline", int8, True, False, False),
        ("int8_baseline", int8, False, False, False),
    ]
    if args.goal_ab:
        variants[1:1] = [("gold_goal", int8, True, False, True)]
        variants.append(("int8_goal", int8, False, False, True))
    elif args.compact_ab:
        variants = [
            ("int8_baseline", int8, False, False, False),
            ("int8_compact", int8, False, False, False),
        ]
    else:
        fp32 = GipformerASR(cfg.model_gipformer_dir, quantize="fp32", decoding_method="modified_beam_search")
        variants.extend([
            ("fp32_beam", fp32, False, False, False),
            ("fp32_beam_state_first", fp32, False, True, False),
        ])
    for name, asr, gold, state_first, track_goal in variants:
        planner = OllamaPlanner(model="qwen3.5:4b", state_first=state_first, track_goal=track_goal)
        variant_cfg = replace(cfg, log_dir=cfg.log_dir / name, COMPACT_TOOL_PROMPT=name == "int8_compact")
        predictions = {}
        times = []
        for row in rows:
            sample = {key: value for key, value in row.items()
                      if key != "label" and (gold or key != "audio_text")}
            started = time.monotonic()
            predictions[row["id"]] = infer(sample, variant_cfg, asr, planner, retriever, use_gold_transcript=gold)
            times.append(time.monotonic() - started)
            logging.info("%s %d/%d %s", name, len(times), len(rows), row["id"])
        from evaluation.scorer import percentile

        first_matches = [
            key for key, label in labels.items()
            if (predictions[key]["tool_calls"] or [{}])[0].get("name")
            == (label["tool_calls"] or [{}])[0].get("name")
        ]
        results["variants"][name] = {
            **evaluate(predictions, labels, executor),
            "first_tool_matches": len(first_matches),
            "first_tool_correct_wrong_state": sum(
                predictions[key]["state_hash"] != labels[key]["state_hash"] for key in first_matches
            ),
            "latency_p95_sec": percentile(times, 95),
        }
        (args.output.parent / f"{name}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in predictions.values()),
            encoding="utf-8",
        )
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(name, results["variants"][name], flush=True)


if __name__ == "__main__":
    main()
