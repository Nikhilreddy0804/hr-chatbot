"""
DeepEval evaluation suite for the HR chatbot.

Usage:
    python -m evaluation.evaluate --api_base http://localhost:8000

Metrics evaluated:
    - Answer Relevancy
    - Faithfulness (groundedness to retrieved context)
    - Contextual Precision
    - Contextual Recall
    - Hallucination
"""

import argparse
import json
import logging
import requests
from datetime import datetime
from pathlib import Path

import deepeval
from deepeval import evaluate
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    HallucinationMetric,
)
from deepeval.test_case import LLMTestCase

from evaluation.test_cases import TEST_CASES

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate HR chatbot with DeepEval")
    p.add_argument("--api_base", default="http://localhost:8000")
    p.add_argument("--threshold", type=float, default=0.7)
    p.add_argument("--output", default="evaluation/results")
    p.add_argument("--use_rag", action="store_true", default=True)
    return p.parse_args()


def query_chatbot(api_base: str, question: str, use_rag: bool) -> tuple[str, list[str]]:
    """Send question to the chatbot and return (answer, retrieved_contexts)."""
    payload = {
        "message": question,
        "session_id": "eval-session",
        "use_rag": use_rag,
        "history": [],
    }
    r = requests.post(f"{api_base}/chat", json=payload, timeout=120)
    r.raise_for_status()
    data = r.json()

    answer = data["answer"]
    contexts = [src["content"] for src in data.get("sources", [])]
    return answer, contexts


def build_test_cases(api_base: str, golden_cases: list[LLMTestCase], use_rag: bool) -> list[LLMTestCase]:
    """Populate actual_output and context from the live chatbot."""
    enriched = []
    for case in golden_cases:
        logger.info(f"Querying: {case.input[:60]}…")
        try:
            actual_output, contexts = query_chatbot(api_base, case.input, use_rag)
            enriched.append(
                LLMTestCase(
                    input=case.input,
                    actual_output=actual_output,
                    expected_output=case.expected_output,
                    context=contexts or list(case.retrieval_context),
                    retrieval_context=contexts or list(case.retrieval_context),
                )
            )
        except Exception as e:
            logger.error(f"Failed to query chatbot for '{case.input[:40]}': {e}")

    return enriched


def build_metrics(threshold: float) -> list:
    return [
        AnswerRelevancyMetric(threshold=threshold, model="gpt-4o-mini"),
        FaithfulnessMetric(threshold=threshold, model="gpt-4o-mini"),
        ContextualPrecisionMetric(threshold=threshold, model="gpt-4o-mini"),
        ContextualRecallMetric(threshold=threshold, model="gpt-4o-mini"),
        HallucinationMetric(threshold=1 - threshold, model="gpt-4o-mini"),
    ]


def save_results(test_cases: list[LLMTestCase], output_dir: str):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    results = []
    for tc in test_cases:
        results.append(
            {
                "input": tc.input,
                "actual_output": tc.actual_output,
                "expected_output": tc.expected_output,
                "metrics": {
                    m.name if hasattr(m, "name") else type(m).__name__: {
                        "score": getattr(m, "score", None),
                        "reason": getattr(m, "reason", None),
                        "success": getattr(m, "success", None),
                    }
                    for m in (tc.metrics_metadata or [])
                },
            }
        )

    out_file = output_path / f"eval_{timestamp}.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2, default=str)

    logger.info(f"Results saved to {out_file}")
    return out_file


def main():
    args = parse_args()

    logger.info(f"Running evaluation against {args.api_base}")
    test_cases = build_test_cases(args.api_base, TEST_CASES, args.use_rag)

    if not test_cases:
        logger.error("No test cases could be built. Is the backend running?")
        return

    metrics = build_metrics(args.threshold)

    logger.info(f"Evaluating {len(test_cases)} test cases with {len(metrics)} metrics…")
    results = evaluate(test_cases, metrics, run_async=False, verbose_mode=True)

    save_results(test_cases, args.output)

    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    for tc in test_cases:
        print(f"\nQ: {tc.input[:70]}")
        for m in tc.metrics_metadata or []:
            name = getattr(m, "name", type(m).__name__)
            score = getattr(m, "score", "N/A")
            success = getattr(m, "success", None)
            status = "✅" if success else "❌"
            print(f"  {status} {name}: {score:.3f}" if isinstance(score, float) else f"  {status} {name}: {score}")
    print("=" * 60)


if __name__ == "__main__":
    main()
