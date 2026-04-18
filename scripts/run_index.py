from rag_app.core.config import get_settings
from rag_app.pipeline.index import build_chunks, index_chunks


if __name__ == "__main__":
    settings = get_settings()
    chunks = build_chunks(settings)
    indexed = index_chunks(settings)
    print(f"Built {len(chunks)} chunks and indexed {indexed} records.")
