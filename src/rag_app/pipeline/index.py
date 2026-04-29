from __future__ import annotations

from typing import Any

from chromadb import PersistentClient
from sentence_transformers import SentenceTransformer

from rag_app.core.config import Settings
from rag_app.core.models import ChunkRecord, NormalizedPage
from rag_app.pipeline.chunking import build_chunk_records
from rag_app.pipeline.ingest import crawl_fastapi_docs
from rag_app.services.document_store import read_jsonl, write_jsonl


def run_ingestion(settings: Settings) -> list[NormalizedPage]:
    pages = crawl_fastapi_docs(
        docs_root=settings.fastapi_docs_root,
        raw_dir=settings.raw_dir,
        max_pages=settings.max_pages,
    )
    write_jsonl(settings.normalized_pages_path, pages)
    return pages


def build_chunks(settings: Settings) -> list[ChunkRecord]:
    pages = read_jsonl(settings.normalized_pages_path, NormalizedPage)
    chunks = build_chunk_records(
        pages=pages,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    write_jsonl(settings.chunks_path, chunks)
    return chunks


def index_chunks(settings: Settings) -> int:
    chunks = read_jsonl(settings.chunks_path, ChunkRecord)
    if not chunks:
        return 0

    client = PersistentClient(path=str(settings.chroma_dir))
    collection = client.get_or_create_collection(name=settings.chroma_collection)
    embedding_model = SentenceTransformer(settings.embedding_model)

    unique_chunks = {chunk.chunk_id: chunk for chunk in chunks}.values()
    ids = [chunk.chunk_id for chunk in unique_chunks]
    texts = [chunk.text for chunk in unique_chunks]
    metadatas: list[dict[str, Any]] = []
    for chunk in unique_chunks:
        payload = chunk.metadata.model_dump(mode="json")
        payload["source_url"] = str(payload["source_url"])
        metadatas.append(payload)

    embeddings = embedding_model.encode(texts, convert_to_numpy=True).tolist()

    batch_size = 5000
    for i in range(0, len(ids), batch_size):
        collection.upsert(
            ids=ids[i : i + batch_size],
            documents=texts[i : i + batch_size],
            metadatas=metadatas[i : i + batch_size],
            embeddings=embeddings[i : i + batch_size],
        )
    return len(ids)
