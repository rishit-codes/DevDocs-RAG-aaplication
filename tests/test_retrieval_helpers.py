from rag_app.services.retrieval import _parse_model_output, RetrievalService


def test_parse_model_output_extracts_cited_ids() -> None:
    answer, citations = _parse_model_output(
        "Use query parameters.\nCited Chunk IDs: abc123, def456"
    )

    assert answer == "Use query parameters."
    assert citations == ["abc123", "def456"]


def test_rrf_merge_combines_ranked_lists() -> None:
    merged = RetrievalService._rrf_merge(
        ["chunk-a", "chunk-b"],
        ["chunk-b", "chunk-c"],
    )

    assert merged[0] == "chunk-b"
    assert set(merged) == {"chunk-a", "chunk-b", "chunk-c"}

