import json
from pathlib import Path

from rag_app.core.config import get_settings
from rag_app.services.evaluation import load_eval_examples, run_eval
from rag_app.services.retrieval import RetrievalService


if __name__ == "__main__":
    settings = get_settings()
    dataset_path = Path("evals") / "fastapi_seed_eval.json"
    examples = load_eval_examples(dataset_path)
    service = RetrievalService(settings)
    results = run_eval(service, examples)
    print(
        json.dumps(
            {
                "total": results.total,
                "answered": results.answered,
                "answer_match_rate": round(results.answer_match_rate, 3),
                "citation_match_rate": round(results.citation_match_rate, 3),
                "answer_rate": round(results.answer_rate, 3),
            },
            indent=2,
        )
    )
