from datetime import datetime

from pydantic import BaseModel, Field, HttpUrl


class NormalizedPage(BaseModel):
    source_url: HttpUrl
    page_title: str
    content_markdown: str
    content_text: str
    doc_version: str = "fastapi-latest"
    crawled_at: datetime


class ChunkMetadata(BaseModel):
    chunk_id: str
    source_url: HttpUrl
    page_title: str
    section_title: str
    doc_version: str = "fastapi-latest"


class ChunkRecord(BaseModel):
    chunk_id: str
    text: str
    metadata: ChunkMetadata


class Citation(BaseModel):
    chunk_id: str
    source_url: HttpUrl
    page_title: str
    section_title: str


class AskRequest(BaseModel):
    question: str = Field(min_length=5, max_length=2000)


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    retrieved_chunk_ids: list[str]


class EvalExample(BaseModel):
    question: str = Field(min_length=5)
    expected_answer: str = Field(min_length=1)
    expected_source_url: HttpUrl
    category: str = Field(min_length=1)
