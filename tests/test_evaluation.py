"""Tests for evaluation helpers — lightweight, no network calls."""

from __future__ import annotations

from rag_app.services.evaluation import EvalResult


def test_eval_result_rates_with_data() -> None:
    result = EvalResult(
        total=10,
        answered=8,
        citation_match_count=6,
        answer_match_count=7,
    )

    assert result.answer_rate == 0.8
    assert result.citation_match_rate == 0.6
    assert result.answer_match_rate == 0.7


def test_eval_result_rates_zero_total() -> None:
    result = EvalResult(total=0, answered=0, citation_match_count=0, answer_match_count=0)

    assert result.answer_rate == 0.0
    assert result.citation_match_rate == 0.0
    assert result.answer_match_rate == 0.0


def test_eval_result_to_dict_keys() -> None:
    result = EvalResult(total=5, answered=4, citation_match_count=3, answer_match_count=4)
    d = result.to_dict()

    assert set(d.keys()) == {
        "total",
        "answered",
        "answer_match_rate",
        "citation_match_rate",
        "answer_rate",
    }
    assert d["total"] == 5
    assert d["answer_rate"] == 0.8
