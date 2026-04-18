from __future__ import annotations

import hashlib

from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_app.core.models import ChunkMetadata, ChunkRecord, NormalizedPage


def _guess_section_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            return stripped.lstrip("#").strip() or fallback
    return fallback


def build_chunk_records(
    pages: list[NormalizedPage],
    chunk_size: int,
    chunk_overlap: int,
) -> list[ChunkRecord]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n```", "\n\n", "\n", " ", ""],
    )

    chunks: list[ChunkRecord] = []
    for page in pages:
        for text in splitter.split_text(page.content_markdown):
            canonical_text = text.strip()
            if not canonical_text:
                continue

            digest = hashlib.sha1(
                f"{page.source_url}|{page.page_title}|{canonical_text}".encode("utf-8")
            ).hexdigest()[:16]
            metadata = ChunkMetadata(
                chunk_id=digest,
                source_url=page.source_url,
                page_title=page.page_title,
                section_title=_guess_section_title(canonical_text, page.page_title),
                doc_version=page.doc_version,
            )
            chunks.append(
                ChunkRecord(
                    chunk_id=digest,
                    text=canonical_text,
                    metadata=metadata,
                )
            )
    return chunks

