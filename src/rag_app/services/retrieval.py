from __future__ import annotations

from collections import defaultdict
from functools import cached_property

from chromadb import PersistentClient
from openai import OpenAI
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from rag_app.core.config import Settings
from rag_app.core.models import AskResponse, ChunkRecord, Citation
from rag_app.services.document_store import read_jsonl


class RetrievalService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.chunks = read_jsonl(settings.chunks_path, ChunkRecord)
        self.chunk_by_id = {chunk.chunk_id: chunk for chunk in self.chunks}
        self.bm25 = (
            BM25Okapi([chunk.text.lower().split() for chunk in self.chunks])
            if self.chunks
            else None
        )

    @cached_property
    def chroma_client(self) -> PersistentClient:
        return PersistentClient(path=str(self.settings.chroma_dir))

    @cached_property
    def collection(self):
        return self.chroma_client.get_or_create_collection(name=self.settings.chroma_collection)

    @cached_property
    def groq_client(self) -> OpenAI | None:
        if not self.settings.groq_api_key:
            return None
        return OpenAI(
            api_key=self.settings.groq_api_key,
            base_url="https://api.groq.com/openai/v1",
        )

    @cached_property
    def embedding_model(self) -> SentenceTransformer:
        return SentenceTransformer(self.settings.embedding_model)

    @cached_property
    def reranker(self) -> CrossEncoder:
        return CrossEncoder(self.settings.reranker_model)

    def check_ready(self) -> tuple[bool, str]:
        if not self.chunks:
            return False, "No indexed chunks found. Run ingestion and indexing first."
        if not self.settings.groq_api_key:
            return False, "GROQ_API_KEY is not configured."
        return True, "ready"

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)

    def _bm25_hits(self, question: str) -> list[str]:
        if not self.bm25:
            return []
        tokenized = question.lower().split()
        scores = self.bm25.get_scores(tokenized)
        ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)
        return [
            self.chunks[index].chunk_id
            for index, score in ranked[: self.settings.bm25_k]
            if score > 0
        ]

    def _vector_hits(self, question: str) -> list[str]:
        if not self.groq_client:
            return []

        collection_count = self.collection.count()
        if collection_count == 0:
            return []

        query_embedding = self.embedding_model.encode([question], convert_to_numpy=True).tolist()[0]
        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(self.settings.vector_k, collection_count),
        )
        return result.get("ids", [[]])[0]

    @staticmethod
    def _rrf_merge(*ranked_lists: list[str], k: int = 60) -> list[str]:
        scores: dict[str, float] = defaultdict(float)
        for ranked_list in ranked_lists:
            for rank, chunk_id in enumerate(ranked_list, start=1):
                scores[chunk_id] += 1 / (k + rank)
        return [
            chunk_id
            for chunk_id, _ in sorted(scores.items(), key=lambda item: item[1], reverse=True)
        ]

    def _rerank(self, question: str, chunk_ids: list[str]) -> list[str]:
        candidates = [
            self.chunk_by_id[chunk_id] for chunk_id in chunk_ids if chunk_id in self.chunk_by_id
        ]
        if not candidates:
            return []

        pairs = [[question, candidate.text] for candidate in candidates[: self.settings.rerank_k]]
        scores = self.reranker.predict(pairs)
        ranked = sorted(
            zip(candidates[: self.settings.rerank_k], scores),
            key=lambda item: item[1],
            reverse=True,
        )
        return [chunk.chunk_id for chunk, _ in ranked[: self.settings.context_k]]

    def _build_prompt(self, question: str, chunk_ids: list[str]) -> str:
        context_parts: list[str] = []
        for chunk_id in chunk_ids:
            chunk = self.chunk_by_id[chunk_id]
            context_parts.append(
                "\n".join(
                    [
                        f"Chunk ID: {chunk.chunk_id}",
                        f"Page: {chunk.metadata.page_title}",
                        f"Section: {chunk.metadata.section_title}",
                        f"Source: {chunk.metadata.source_url}",
                        chunk.text,
                    ]
                )
            )

        context = "\n\n---\n\n".join(context_parts)
        return (
            "Answer the question using only the provided context. "
            "If the answer is not supported by the context, say exactly: I don't know.\n\n"
            f"Question: {question}\n\n"
            f"Context:\n{context}\n\n"
            "Return a concise answer followed by a line starting with Cited Chunk IDs: "
            "and a comma-separated list of chunk IDs you used."
        )

    def answer(self, question: str) -> AskResponse:
        ready, reason = self.check_ready()
        if not ready:
            raise ValueError(reason)

        merged = self._rrf_merge(self._bm25_hits(question), self._vector_hits(question))
        top_ids = self._rerank(question, merged)
        if not top_ids:
            return AskResponse(answer="I don't know.", citations=[], retrieved_chunk_ids=[])

        completion = self.groq_client.chat.completions.create(
            model=self.settings.chat_model,
            messages=[{"role": "user", "content": self._build_prompt(question, top_ids)}],
        )
        output_text = completion.choices[0].message.content.strip()
        answer_text, cited_ids = _parse_model_output(output_text)
        top_id_set = set(top_ids)
        valid_ids = [chunk_id for chunk_id in cited_ids if chunk_id in top_id_set]
        citations = [_to_citation(self.chunk_by_id[chunk_id]) for chunk_id in valid_ids]
        if answer_text != "I don't know." and not citations:
            answer_text = "I don't know."

        return AskResponse(
            answer=answer_text,
            citations=citations,
            retrieved_chunk_ids=top_ids,
        )


def _parse_model_output(output_text: str) -> tuple[str, list[str]]:
    marker = "Cited Chunk IDs:"
    if marker not in output_text:
        return output_text.strip(), []

    answer_text, cited_tail = output_text.split(marker, maxsplit=1)
    cited_ids = [item.strip() for item in cited_tail.split(",") if item.strip()]
    return answer_text.strip(), cited_ids


def _to_citation(chunk: ChunkRecord) -> Citation:
    return Citation(
        chunk_id=chunk.chunk_id,
        source_url=chunk.metadata.source_url,
        page_title=chunk.metadata.page_title,
        section_title=chunk.metadata.section_title,
    )


def service_status(service: RetrievalService) -> dict[str, str | int]:
    ready, reason = service.check_ready()
    return {
        "status": "ready" if ready else "not_ready",
        "reason": reason,
        "chunk_count": len(service.chunks),
    }
