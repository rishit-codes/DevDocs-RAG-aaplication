"""
run_eval.py — Lightweight local eval (no LLM judge, CI-safe).

Usage:
    python scripts/run_eval.py

Writes results to evals/eval_results.json.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rag_app.core.config import get_settings
from rag_app.services.evaluation import load_eval_examples, run_eval
from rag_app.services.retrieval import RetrievalService

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_PATH = Path("evals") / "eval_results.json"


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

    results = run_eval(service, examples)
    payload = results.to_dict()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n── Lightweight Eval Results ───────────────────────")
    for key, value in payload.items():
        print(f"  {key:<24} {value}")
    print(f"\nResults saved → {OUTPUT_PATH}")
