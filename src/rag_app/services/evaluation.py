from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from rag_app.core.models import EvalExample
from rag_app.services.retrieval import RetrievalService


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
        if any(str(citation.source_url) == str(example.expected_source_url) for citation in response.citations):
            citation_match_count += 1

    return EvalResult(
        total=len(examples),
        answered=answered,
        citation_match_count=citation_match_count,
        answer_match_count=answer_match_count,
    )
