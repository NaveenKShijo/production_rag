"""Opt-in regression gate for the live indexed corpus."""

import asyncio
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evals.run_eval import (
    assert_thresholds,
    deterministic_abstention_metrics,
    run_evaluation,
)


def test_quality_thresholds_fail_below_configured_floors():
    with pytest.raises(AssertionError, match="Faithfulness.*Abstention Accuracy"):
        assert_thresholds(
            {"faithfulness": 0.79, "abstention_accuracy": 0.80},
            min_faithfulness=0.80,
            min_abstention_accuracy=0.90,
        )


def test_abstention_rates_use_expected_answerability():
    metrics = deterministic_abstention_metrics(
        [
            {"expected_abstention": True, "abstained": True},
            {"expected_abstention": True, "abstained": False},
            {"expected_abstention": False, "abstained": True},
            {"expected_abstention": False, "abstained": False},
        ]
    )
    assert metrics["abstention_accuracy"] == 0.5
    assert metrics["true_refusal_rate"] == 0.5
    assert metrics["false_refusal_rate"] == 0.5


@pytest.mark.skipif(
    os.getenv("RAG_EVAL_RUN", "0").lower() not in {"1", "true", "yes"},
    reason="Set RAG_EVAL_RUN=1 to evaluate the live indexed corpus",
)
def test_live_corpus_meets_quality_thresholds():
    metrics = asyncio.run(run_evaluation())
    assert_thresholds(
        metrics,
        min_faithfulness=float(os.getenv("RAG_EVAL_MIN_FAITHFULNESS", "0.80")),
        min_abstention_accuracy=float(os.getenv("RAG_EVAL_MIN_ABSTENTION_ACCURACY", "0.90")),
    )
