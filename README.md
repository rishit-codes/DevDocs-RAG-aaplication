# DevDocs RAG

> Ask questions across developer documentation. Get grounded, cited answers. No hallucinations.

A production-grade **Retrieval-Augmented Generation (RAG)** system for developer documentation. Hybrid retrieval pipeline — BM25 + semantic search + cross-encoder reranking — backed by Groq's LLaMA-3 for fast, citation-grounded answers across multiple documentation corpora.

**Supported corpora:** FastAPI · LangChain · Pydantic v2

---

## How It Works

```
User Query
    │
    ├── BM25 (rank-bm25)                   keyword retrieval        → top 10
    ├── Vector Search (ChromaDB)            semantic retrieval       → top 10
    │         all-MiniLM-L6-v2
    │
    ├── RRF Fusion                          merge + re-score
    │
    ├── Cross-Encoder Reranker              top 20 → top 5
    │         ms-marco-MiniLM-L-6-v2
    │
    └── Groq LLaMA-3.1-8b-instant          answer + citations
```

Keyword search catches exact-term matches. Vector search handles semantic intent. RRF merges both lists without score-scale bias. The cross-encoder reranker is the single biggest quality lever before context hits the LLM.

---

## Tech Stack

| Layer | Tool |
|---|---|
| LLM | Groq `llama-3.1-8b-instant` |
| Embeddings | `all-MiniLM-L6-v2` (local, no API cost) |
| Vector Store | ChromaDB |
| Keyword Search | rank-bm25 |
| Fusion | Reciprocal Rank Fusion (RRF) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| API | FastAPI + Uvicorn |
| Frontend | Streamlit |
| Evaluation | Lightweight + Ragas |
| Deployment | Docker + Railway |
| CI | GitHub Actions |

---

## Quickstart

```bash
git clone https://github.com/<your-username>/devdocs-rag.git
cd devdocs-rag

python -m venv .venv
source .venv/bin/activate        # Linux/Mac
# .venv\Scripts\activate         # Windows

pip install -e .[dev]
cp .env.example .env             # add GROQ_API_KEY

python scripts/run_ingest.py     # crawl + normalize docs
python scripts/run_index.py      # chunk, embed, store in ChromaDB
uvicorn rag_app.main:app --reload
```

Swagger UI at [http://localhost:8000/docs](http://localhost:8000/docs) · Streamlit UI: `streamlit run streamlit_app.py`

---


## API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Liveness check |
| `GET` | `/ready` | Readiness — verifies chunk count + API key |
| `POST` | `/ask` | Ask a question, returns answer + citations |

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I declare query parameters in FastAPI?"}'
```

```json
{
  "answer": "Query parameters are declared as function arguments...",
  "citations": [
    { "source_url": "https://fastapi.tiangolo.com/tutorial/query-params/", "section": "Query Parameters" }
  ]
}
```

If no relevant context is found, the API returns `"I don't know"` — hallucination is not an option.

---

## Evaluation

Two-tier evaluation strategy to separate CI speed from answer quality:

| Tier | Tool | When |
|---|---|---|
| Lightweight | `services/evaluation.py` | Every run, CI-safe |
| Full | Ragas | On-demand / scheduled |

**Ragas metrics:** `faithfulness` · `answer_relevancy` · `context_precision` · `context_recall`

**Eval dataset:** 35 hand-written Q&A pairs across all major FastAPI tutorial sections. Results written to `evals/eval_results.json` and `evals/ragas_results.json`.

```bash
python scripts/run_eval.py           # lightweight
pip install -e .[eval]
python scripts/run_eval_ragas.py     # full Ragas
```

---

## CI

GitHub Actions on every push and PR: `ruff` lint · format check · syntax validation · `pytest`. Full Ragas evaluation is manual — requires a live API key and indexed corpus.

---

## License

MIT
