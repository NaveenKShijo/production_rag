"""Run the golden query set against the live PostgreSQL and Qdrant corpus."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import select

from rag_system.config import get_settings
from rag_system.db.models import Document
from rag_system.db.qdrant_setup import create_qdrant_client
from rag_system.db.session import SessionFactory, engine
from rag_system.retrieval.service import QueryService

DEFAULT_DATASET = Path(__file__).with_name("golden_dataset.json")
CATEGORIES = {"direct_factoid", "multi_hop", "unanswerable"}


@dataclass(frozen=True)
class EvalExample:
    id: str
    category: str
    query: str
    reference_answer: str
    should_abstain: bool


def load_dataset(path: Path = DEFAULT_DATASET) -> list[EvalExample]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("Golden dataset must be an object with schema_version 1")
    examples = payload.get("examples")
    if not isinstance(examples, list) or not examples:
        raise ValueError("Golden dataset must contain at least one example")
    parsed: list[EvalExample] = []
    ids: set[str] = set()
    for item in examples:
        if not isinstance(item, dict):
            raise TypeError("Each golden dataset example must be an object")
        example = EvalExample(
            id=_required_string(item, "id"),
            category=_required_string(item, "category"),
            query=_required_string(item, "query"),
            reference_answer=_required_string(item, "reference_answer"),
            should_abstain=item.get("should_abstain"),
        )
        if example.category not in CATEGORIES:
            raise ValueError(f"Unsupported category {example.category!r} in {example.id}")
        if not isinstance(example.should_abstain, bool):
            raise TypeError(f"{example.id}.should_abstain must be a boolean")
        if (example.category == "unanswerable") != example.should_abstain:
            raise ValueError(f"{example.id}: category and should_abstain disagree")
        if example.id in ids:
            raise ValueError(f"Duplicate golden example id: {example.id}")
        ids.add(example.id)
        parsed.append(example)
    if not CATEGORIES.issubset({example.category for example in parsed}):
        raise ValueError("Golden dataset must cover direct_factoid, multi_hop, and unanswerable")
    return parsed


def _required_string(item: dict[str, Any], key: str) -> str:
    value = item.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Golden dataset field {key!r} must be a non-empty string")
    return value.strip()


async def collect_outputs(examples: list[EvalExample]) -> list[dict[str, Any]]:
    settings = get_settings()
    if settings.voyage_api_key is None:
        raise RuntimeError("VOYAGE_API_KEY is required to run the corpus evaluation")
    if settings.llm_api_key is None:
        raise RuntimeError("LLM_API_KEY is required to run the corpus evaluation")

    outputs: list[dict[str, Any]] = []
    async with SessionFactory() as session:
        indexed_documents = list((await session.scalars(
            select(Document.id).where(Document.status == "indexed", Document.scope == "shared")
        )).all())
        if not indexed_documents:
            raise RuntimeError("No indexed shared documents found in PostgreSQL for corpus evaluation")
        qdrant = create_qdrant_client()
        try:
            point_count = await qdrant.count(
                collection_name=settings.qdrant_collection,
                exact=True,
            )
        finally:
            await qdrant.close()
        if point_count.count < 1:
            raise RuntimeError("Qdrant contains no indexed child chunks for corpus evaluation")
        service = QueryService(session)
        for example in examples:
            result = await service.query(example.query, document_ids=indexed_documents)
            outputs.append(
                {
                    "id": example.id,
                    "category": example.category,
                    "user_input": example.query,
                    "response": result.answer,
                    "retrieved_contexts": list(result.contexts),
                    "reference": example.reference_answer,
                    "expected_abstention": example.should_abstain,
                    "abstained": result.abstained,
                }
            )
    return outputs


def deterministic_abstention_metrics(outputs: list[dict[str, Any]]) -> dict[str, float | int]:
    total = len(outputs)
    if not total:
        raise ValueError("Cannot compute metrics for an empty evaluation set")
    correct = sum(item["expected_abstention"] == item["abstained"] for item in outputs)
    unanswerable = [item for item in outputs if item["expected_abstention"]]
    answerable = [item for item in outputs if not item["expected_abstention"]]
    true_refusals = sum(item["abstained"] for item in unanswerable)
    false_refusals = sum(item["abstained"] for item in answerable)
    return {
        "abstention_accuracy": correct / total,
        "true_refusal_rate": true_refusals / len(unanswerable) if unanswerable else 0.0,
        "false_refusal_rate": false_refusals / len(answerable) if answerable else 0.0,
        "examples": total,
        "unanswerable_examples": len(unanswerable),
        "answerable_examples": len(answerable),
    }


def compute_ragas_metrics(outputs: list[dict[str, Any]]) -> dict[str, float]:
    """Use Ragas legacy dataset API for reference-based context metrics."""
    from langchain_openai import ChatOpenAI
    from ragas import EvaluationDataset, evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall

    settings = get_settings()
    if settings.llm_api_key is None:
        raise RuntimeError("LLM_API_KEY is required to score Ragas metrics")
    model = os.getenv("RAG_EVAL_MODEL", settings.llm_model)
    evaluator = LangchainLLMWrapper(
        ChatOpenAI(
            model=model,
            api_key=settings.llm_api_key.get_secret_value(),
            base_url=settings.llm_api_base_url.rstrip("/"),
            temperature=0,
        )
    )
    answerable = [item for item in outputs if not item["expected_abstention"]]
    if not answerable:
        raise ValueError("Ragas Faithfulness and context metrics need answerable examples")
    dataset = EvaluationDataset.from_list(
        [
            {
                "user_input": item["user_input"],
                "response": item["response"],
                "retrieved_contexts": item["retrieved_contexts"],
                "reference": item["reference"],
            }
            for item in answerable
        ]
    )
    result = evaluate(
        dataset=dataset,
        metrics=[Faithfulness(), LLMContextRecall(), LLMContextPrecisionWithReference()],
        llm=evaluator,
        show_progress=False,
        raise_exceptions=True,
    )
    metric_values = result.to_pandas().mean(numeric_only=True).to_dict()
    column_names = {
        "faithfulness": "faithfulness",
        "context_recall": "context_recall",
        "context_precision": "llm_context_precision_with_reference",
    }
    scores: dict[str, float] = {}
    for output_name, column_name in column_names.items():
        value = metric_values.get(column_name)
        if value is None or not math.isfinite(float(value)):
            raise RuntimeError(f"Ragas returned no finite score for {output_name}")
        scores[output_name] = float(value)
    return scores


async def run_evaluation(dataset_path: Path = DEFAULT_DATASET) -> dict[str, float | int]:
    examples = load_dataset(dataset_path)
    outputs = await collect_outputs(examples)
    metrics: dict[str, float | int] = deterministic_abstention_metrics(outputs)
    metrics.update(compute_ragas_metrics(outputs))
    return metrics


def assert_thresholds(
    metrics: dict[str, float | int],
    *,
    min_faithfulness: float,
    min_abstention_accuracy: float,
) -> None:
    failures = []
    faithfulness = float(metrics["faithfulness"])
    abstention_accuracy = float(metrics["abstention_accuracy"])
    if not math.isfinite(faithfulness) or faithfulness < min_faithfulness:
        failures.append(f"Faithfulness {faithfulness:.3f} < {min_faithfulness:.3f}")
    if not math.isfinite(abstention_accuracy) or abstention_accuracy < min_abstention_accuracy:
        failures.append(
            f"Abstention Accuracy {abstention_accuracy:.3f} < {min_abstention_accuracy:.3f}"
        )
    if failures:
        raise AssertionError("Evaluation thresholds failed: " + "; ".join(failures))


def print_summary(metrics: dict[str, float | int]) -> None:
    rows = [
        ("Faithfulness", "faithfulness"),
        ("Context Recall", "context_recall"),
        ("Context Precision", "context_precision"),
        ("Abstention Accuracy", "abstention_accuracy"),
        ("True Refusal Rate", "true_refusal_rate"),
        ("False Refusal Rate", "false_refusal_rate"),
    ]
    print("\n| Metric | Score |\n|---|---:|")
    for label, key in rows:
        print(f"| {label} | {float(metrics[key]):.3f} |")
    print(f"\nEvaluated {metrics['examples']} examples against the live indexed corpus.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument(
        "--min-faithfulness",
        type=float,
        default=float(os.getenv("RAG_EVAL_MIN_FAITHFULNESS", "0.80")),
    )
    parser.add_argument(
        "--min-abstention-accuracy",
        type=float,
        default=float(os.getenv("RAG_EVAL_MIN_ABSTENTION_ACCURACY", "0.90")),
    )
    parser.add_argument("--check-thresholds", action="store_true")
    args = parser.parse_args()
    try:
        metrics = asyncio.run(run_evaluation(args.dataset))
    except RuntimeError as exc:
        parser.error(str(exc))
    finally:
        asyncio.run(engine.dispose())
    print_summary(metrics)
    if args.check_thresholds:
        assert_thresholds(
            metrics,
            min_faithfulness=args.min_faithfulness,
            min_abstention_accuracy=args.min_abstention_accuracy,
        )


if __name__ == "__main__":
    main()
