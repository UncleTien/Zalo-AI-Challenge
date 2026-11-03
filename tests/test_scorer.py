from evaluation.scorer import InternalScorer
import pytest
from zaic_tools.utils import state_hash


def test_score_sample_exact_and_partial_match():
    scorer = InternalScorer()
    label = {"tool_calls": [{"name": "a", "arguments": {"x": 1}}, {"name": "b", "arguments": {}}], "final_state": "h"}
    exact = scorer.score_sample({"tool_calls": label["tool_calls"], "state_hash": "h", "elapsed_ms": 10}, label)
    assert exact.tool_call_precision == exact.tool_call_recall == exact.tool_call_f1 == 1.0
    assert exact.state_match
    partial = scorer.score_sample({"tool_calls": [label["tool_calls"][0]], "state_hash": "bad", "elapsed_ms": 20}, label)
    assert partial.tool_call_precision == 1.0
    assert partial.tool_call_recall == 0.5
    assert partial.tool_call_f1 == 2 / 3
    assert not partial.state_match


def test_score_split_rates_and_latency():
    scorer = InternalScorer()
    labels = [{"tool_calls": [], "final_state": "h"}, {"tool_calls": [], "final_state": "h"}]
    predictions = [
        {"tool_calls": [], "state_hash": "h", "elapsed_ms": 10, "schema_errors": 1},
        {"tool_calls": [], "state_hash": "bad", "elapsed_ms": 20, "noop_failures": 1},
    ]
    score = scorer.score_split(predictions, labels)
    assert score.state_match_rate == 0.5
    assert score.schema_error_rate == score.noop_failure_rate == 0.5
    assert score.latency_p50_ms == 15
    assert score.latency_max_ms == 20


def test_baselines_are_reported_separately():
    scorer = InternalScorer()
    pair = ([{"tool_calls": [], "state_hash": "h"}], [{"tool_calls": [], "final_state": "h"}])
    report = scorer.score_baselines(pair, pair)
    assert set(report) == {"Gold_Transcript", "Full-ASR"}


def test_final_state_dict_is_hashed_with_competition_utility():
    final_state = {"calendar": {"events": []}}
    score = InternalScorer().score_sample(
        {"tool_calls": [], "state_hash": state_hash(final_state)},
        {"tool_calls": [], "final_state": final_state},
    )
    assert score.state_match


def test_score_split_rejects_id_order_mismatch():
    scorer = InternalScorer()
    with pytest.raises(ValueError, match="matching id order"):
        scorer.score_split(
            [{"id": "a", "tool_calls": []}, {"id": "b", "tool_calls": []}],
            [{"id": "b", "tool_calls": []}, {"id": "a", "tool_calls": []}],
        )

