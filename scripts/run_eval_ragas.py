"""
run_eval_ragas.py — Full Ragas evaluation pipeline.

Usage:
    python scripts/run_eval_ragas.py

Writes results to evals/ragas_results.json.
Requires: pip install ragas datasets langchain-openai
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

# Ensure src is on the path when run directly
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rag_app.core.config import get_settings
from rag_app.services.evaluation import load_eval_examples, run_ragas_eval
from rag_app.services.retrieval import RetrievalService

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_PATH = Path("evals") / "ragas_results.json"


if __name__ == "__main__":
    settings = get_settings()
    dataset_path = Path("evals") / "fastapi_seed_eval.json"

    if not dataset_path.exists():
        logger.error("Eval dataset not found at %s", dataset_path)
        sys.exit(1)

    examples = load_eval_examples(dataset_path)
    logger.info("Loaded %d eval examples.", len(examples))

    service = RetrievalService(settings)
    ready, reason = service.check_ready()
    if not ready:
        logger.error("Service not ready: %s", reason)
        sys.exit(1)

    try:
        scores = run_ragas_eval(
            service=service,
            examples=examples,
            chat_model=settings.chat_model,
            groq_api_key=settings.groq_api_key,
        )
    except (ImportError, RuntimeError, ValueError) as exc:
        logger.error("Ragas evaluation failed: %s", exc)
        sys.exit(1)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(scores, indent=2), encoding="utf-8")

    print("\n── Ragas Evaluation Results ──────────────────────")
    for metric, value in scores.items():
        print(f"  {metric:<24} {value}")
    print(f"\nResults saved → {OUTPUT_PATH}")
