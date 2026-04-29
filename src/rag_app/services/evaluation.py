from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rag_app.core.models import EvalExample
from rag_app.services.retrieval import RetrievalService

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lightweight eval (no external LLM judge — fast, CI-safe)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class EvalResult:
    total: int
    answered: int
    citation_match_count: int
    answer_match_count: int

    @property
    def answer_match_rate(self) -> float:
        return self.answer_match_count / self.total if self.total else 0.0

    @property
    def citation_match_rate(self) -> float:
        return self.citation_match_count / self.total if self.total else 0.0

    @property
    def answer_rate(self) -> float:
        return self.answered / self.total if self.total else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "answered": self.answered,
            "answer_match_rate": round(self.answer_match_rate, 3),
            "citation_match_rate": round(self.citation_match_rate, 3),
            "answer_rate": round(self.answer_rate, 3),
        }


def load_eval_examples(path: Path) -> list[EvalExample]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [EvalExample.model_validate(item) for item in payload]


def run_eval(service: RetrievalService, examples: list[EvalExample]) -> EvalResult:
    answered = 0
    citation_match_count = 0
    answer_match_count = 0

    for example in examples:
        response = service.answer(example.question)
        normalized_answer = response.answer.strip().lower()
        expected_answer = example.expected_answer.strip().lower()
        if normalized_answer and normalized_answer != "i don't know.":
            answered += 1
        if expected_answer in normalized_answer:
            answer_match_count += 1
        if any(
            str(citation.source_url) == str(example.expected_source_url)
            for citation in response.citations
        ):
            citation_match_count += 1

    return EvalResult(
        total=len(examples),
        answered=answered,
        citation_match_count=citation_match_count,
        answer_match_count=answer_match_count,
    )


# ---------------------------------------------------------------------------
# Ragas eval (requires: pip install ragas datasets)
# ---------------------------------------------------------------------------


def run_ragas_eval(
    service: RetrievalService,
    examples: list[EvalExample],
    chat_model: str = "llama-3.1-8b-instant",
    groq_api_key: str | None = None,
) -> dict[str, Any]:
    """
    Run Ragas evaluation metrics:
        - faithfulness
        - answer_relevancy
        - context_precision
        - context_recall

    Uses Groq as the LLM judge via the OpenAI-compat API.
    Returns a dict of metric → float score.
    """
    try:
        from datasets import Dataset
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
        from ragas import evaluate
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except ImportError as exc:
        raise ImportError(
            "Ragas evaluation requires extra packages. "
            "Install them with: pip install ragas datasets langchain-openai"
        ) from exc

    logger.info("Building Ragas dataset from %d examples…", len(examples))

    questions: list[str] = []
    answers: list[str] = []
    contexts: list[list[str]] = []
    ground_truths: list[str] = []

    for example in examples:
        try:
            response = service.answer(example.question)
        except Exception:
            logger.warning("Skipping example '%s' — retrieval error.", example.question)
            continue

        ctx_texts = [
            service.chunk_by_id[cid].text
            for cid in response.retrieved_chunk_ids
            if cid in service.chunk_by_id
        ]
        if not ctx_texts:
            logger.warning("Skipping example '%s' — no context chunks.", example.question)
            continue

        questions.append(example.question)
        answers.append(response.answer)
        contexts.append(ctx_texts)
        ground_truths.append(example.expected_answer)

    if not questions:
        raise RuntimeError("No valid examples to evaluate — check your index and API key.")

    dataset = Dataset.from_dict(
        {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths,
        }
    )

    # Wire up Groq as the judge LLM via OpenAI-compat endpoint
    if not groq_api_key:
        raise ValueError("GROQ_API_KEY is required for Ragas evaluation.")

    groq_llm = ChatOpenAI(
        model=chat_model,
        openai_api_key=groq_api_key,
        openai_api_base="https://api.groq.com/openai/v1",
    )
    # Ragas needs embeddings for answer_relevancy — use a cheap, local-friendly model
    groq_embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=groq_api_key,
        openai_api_base="https://api.groq.com/openai/v1",
    )

    logger.info("Running Ragas evaluate()…")
    result = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=groq_llm,
        embeddings=groq_embeddings,
    )

    scores: dict[str, Any] = {
        "faithfulness": round(float(result["faithfulness"]), 4),
        "answer_relevancy": round(float(result["answer_relevancy"]), 4),
        "context_precision": round(float(result["context_precision"]), 4),
        "context_recall": round(float(result["context_recall"]), 4),
        "sample_count": len(questions),
    }
    return scores
