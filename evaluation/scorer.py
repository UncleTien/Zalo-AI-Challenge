"""Internal, train-only scorer for LifeMate predictions."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, asdict
from typing import Any, Iterable



def percentile(values: list[float], p: float) -> float:
    """Small local percentile helper so evaluation does not depend on a CLI script."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (p / 100.0) * (len(ordered) - 1)
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = rank - lower
    return float(ordered[lower] + (ordered[upper] - ordered[lower]) * fraction)


@dataclass(frozen=True)
class SampleScore:
    state_match: bool
    tool_call_precision: float
    tool_call_recall: float
    tool_call_f1: float
    schema_errors: int
    noop_failures: int
    parse_retries: int
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SplitScore:
    state_match_rate: float
    avg_precision: float
    avg_recall: float
    avg_f1: float
    schema_error_rate: float
    noop_failure_rate: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    latency_max_ms: float
    samples: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _canonical_call(call: Any) -> str:
    if not isinstance(call, dict):
        return json.dumps({"__invalid_call__": repr(call)}, ensure_ascii=False, sort_keys=True)
    return json.dumps(call, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


class InternalScorer:
    """Score predictions against train labels only; no dataset access is performed."""

    @staticmethod
    def _expected_state(label: dict[str, Any]) -> Any:
        if isinstance(label.get("state_hash"), str):
            return label["state_hash"]
        final = label.get("final_state")
        if isinstance(final, dict):
            if isinstance(final.get("state_hash"), str):
                return final["state_hash"]
            try:
                from zaic_tools.utils import state_hash as compute_state_hash
            except ImportError as exc:
                raise RuntimeError("zaic_tools is required to hash label.final_state") from exc
            return compute_state_hash(final)
        return final

    def score_sample(self, predicted: dict[str, Any], label: dict[str, Any]) -> SampleScore:
        predicted_calls = predicted.get("tool_calls") or []
        expected_calls = label.get("tool_calls") or []
        pred_counter = Counter(_canonical_call(call) for call in predicted_calls)
        expected_counter = Counter(_canonical_call(call) for call in expected_calls)
        matched = sum((pred_counter & expected_counter).values())
        precision = matched / len(predicted_calls) if predicted_calls else (1.0 if not expected_calls else 0.0)
        recall = matched / len(expected_calls) if expected_calls else (1.0 if not predicted_calls else 0.0)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        expected_state = self._expected_state(label)
        state_match = predicted.get("state_hash") == expected_state
        return SampleScore(
            state_match=state_match,
            tool_call_precision=precision,
            tool_call_recall=recall,
            tool_call_f1=f1,
            schema_errors=int(predicted.get("schema_errors", 0)),
            noop_failures=int(predicted.get("noop_failures", 0)),
            parse_retries=int(predicted.get("parse_retries", 0)),
            elapsed_ms=float(predicted.get("elapsed_ms", 0.0)),
        )

    def score_split(self, predictions: list[dict[str, Any]], labels: list[dict[str, Any]]) -> SplitScore:
        if len(predictions) != len(labels):
            raise ValueError("predictions and labels must have equal length")
        prediction_ids = [item.get("id") for item in predictions]
        label_ids = [item.get("id") for item in labels]
        if any(value is not None for value in prediction_ids + label_ids) and prediction_ids != label_ids:
            raise ValueError("predictions and labels must have matching id order")
        scores = [self.score_sample(prediction, label) for prediction, label in zip(predictions, labels)]
        n = len(scores)
        latencies = [score.elapsed_ms for score in scores]
        return SplitScore(
            state_match_rate=sum(score.state_match for score in scores) / n if n else 0.0,
            avg_precision=sum(score.tool_call_precision for score in scores) / n if n else 0.0,
            avg_recall=sum(score.tool_call_recall for score in scores) / n if n else 0.0,
            avg_f1=sum(score.tool_call_f1 for score in scores) / n if n else 0.0,
            schema_error_rate=sum(score.schema_errors > 0 for score in scores) / n if n else 0.0,
            noop_failure_rate=sum(score.noop_failures > 0 for score in scores) / n if n else 0.0,
            latency_p50_ms=percentile(latencies, 50),
            latency_p95_ms=percentile(latencies, 95),
            latency_p99_ms=percentile(latencies, 99),
            latency_max_ms=max(latencies) if latencies else 0.0,
            samples=n,
        )

    def score_baselines(
        self,
        gold_transcript_predictions: tuple[list[dict[str, Any]], list[dict[str, Any]]],
        full_asr_predictions: tuple[list[dict[str, Any]], list[dict[str, Any]]],
    ) -> dict[str, dict[str, Any]]:
        """Return separate Gold_Transcript and Full-ASR reports."""

        return {
            "Gold_Transcript": self.score_split(*gold_transcript_predictions).to_dict(),
            "Full-ASR": self.score_split(*full_asr_predictions).to_dict(),
        }

