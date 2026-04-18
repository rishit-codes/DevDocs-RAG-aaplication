from datetime import datetime, timezone

from rag_app.core.models import NormalizedPage
from rag_app.pipeline.chunking import build_chunk_records


def test_chunking_preserves_metadata_and_generates_chunk_ids() -> None:
    page = NormalizedPage(
        source_url="https://fastapi.tiangolo.com/tutorial/path-params/",
        page_title="Path Params - FastAPI",
        content_markdown="# Path Parameters\n\nUse path parameters in your route.",
        content_text="Path Parameters\nUse path parameters in your route.",
        crawled_at=datetime.now(timezone.utc),
    )

    chunks = build_chunk_records([page], chunk_size=700, chunk_overlap=100)

    assert len(chunks) == 1
    assert chunks[0].metadata.page_title == "Path Params - FastAPI"
    assert chunks[0].metadata.section_title == "Path Parameters"
    assert chunks[0].chunk_id

