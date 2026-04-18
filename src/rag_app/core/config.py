from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    groq_api_key: str | None = Field(default=None, alias="GROQ_API_KEY")
    fastapi_docs_root: str = Field(
        default="https://fastapi.tiangolo.com/",
        alias="RAG_FASTAPI_DOCS_ROOT",
    )
    data_dir: Path = Field(default=Path("./data"), alias="RAG_DATA_DIR")
    raw_dir: Path = Field(default=Path("./data/raw"), alias="RAG_RAW_DIR")
    normalized_dir: Path = Field(default=Path("./data/normalized"), alias="RAG_NORMALIZED_DIR")
    processed_dir: Path = Field(default=Path("./data/processed"), alias="RAG_PROCESSED_DIR")
    chroma_dir: Path = Field(default=Path("./data/chroma"), alias="RAG_CHROMA_DIR")
    chroma_collection: str = Field(default="fastapi-docs", alias="RAG_CHROMA_COLLECTION")
    embedding_model: str = Field(default="all-MiniLM-L6-v2", alias="RAG_EMBEDDING_MODEL")
    chat_model: str = Field(default="llama-3.1-8b-instant", alias="RAG_CHAT_MODEL")
    reranker_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        alias="RAG_RERANKER_MODEL",
    )
    chunk_size: int = Field(default=700, alias="RAG_CHUNK_SIZE")
    chunk_overlap: int = Field(default=100, alias="RAG_CHUNK_OVERLAP")
    max_pages: int = Field(default=250, alias="RAG_MAX_PAGES")
    bm25_k: int = Field(default=10, alias="RAG_BM25_K")
    vector_k: int = Field(default=10, alias="RAG_VECTOR_K")
    rerank_k: int = Field(default=20, alias="RAG_RERANK_K")
    context_k: int = Field(default=5, alias="RAG_CONTEXT_K")

    @property
    def normalized_pages_path(self) -> Path:
        return self.normalized_dir / "pages.jsonl"

    @property
    def chunks_path(self) -> Path:
        return self.processed_dir / "chunks.jsonl"

    def ensure_directories(self) -> None:
        for path in (
            self.data_dir,
            self.raw_dir,
            self.normalized_dir,
            self.processed_dir,
            self.chroma_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings

