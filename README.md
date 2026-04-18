# Dev Docs RAG

MVP implementation for the locked FastAPI documentation RAG plan in
`dev_docs_rag_implementation_plan.md`.

## Scope

- Crawl official FastAPI documentation pages
- Normalize pages to local JSON
- Chunk and embed documents into ChromaDB
- Run hybrid retrieval with BM25 + vector search + RRF
- Re-rank with a local cross-encoder
- Answer queries through a FastAPI API with citations

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e .[dev]
copy .env.example .env
```

Set `OPENAI_API_KEY` in `.env` before indexing or querying.

## Commands

Ingest and normalize FastAPI docs:

```bash
python scripts/run_ingest.py
```

Build chunk artifacts and Chroma index:

```bash
python scripts/run_index.py
```

Run the local seed evaluation:

```bash
python scripts/run_eval.py
```

Run the API:

```bash
uvicorn rag_app.main:app --reload
```

## API

- `GET /health`
- `GET /ready`
- `POST /ask`

Sample request:

```json
{
  "question": "How do I declare query parameters in FastAPI?"
}
```

## Current State

This repo now contains the initial MVP scaffold and core pipeline code. Dependency installation,
live crawling, indexing, and end-to-end verification still need to be run locally with network access.

## CI

GitHub Actions now runs syntax checks and unit tests on pushes and pull requests. Full retrieval
evaluation remains a local or manually triggered workflow because it depends on indexed docs,
model access, and external downloads.
