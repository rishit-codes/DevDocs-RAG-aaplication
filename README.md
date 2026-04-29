# DevDocs Hybrid RAG System

> **A production-grade, citation-grounded Retrieval-Augmented Generation (RAG) system built to eliminate hallucinations in developer documentation assistance.**

![DevDocs RAG](https://img.shields.io/badge/Status-Production_Ready-success) ![Python](https://img.shields.io/badge/Python-3.12+-blue.svg) ![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg) ![Streamlit](https://img.shields.io/badge/Streamlit-1.39+-FF4B4B.svg)

## 🚀 Overview

General-purpose LLMs struggle with developer tools: they hallucinate APIs, hallucinate library versions, and fabricate code snippets. **DevDocs RAG** solves this by strictly grounding answers in official documentation. 

This project demonstrates a rigorous, modern approach to AI engineering, featuring a **Hybrid Retrieval Pipeline**, **Cross-Encoder Reranking**, **Strict Citation Enforcement**, and a **Two-Tier Quantitative Evaluation System**.

**Currently Supported Corpora:** FastAPI, LangChain, Pydantic v2

---

## 🧠 Architectural Deep Dive

This is not a basic LangChain wrapper. The pipeline is heavily optimized for retrieval precision and factual accuracy:

### 1. Ingestion & Chunking
- **Structure-Aware Splitting:** Uses recursive character splitting optimized to preserve Markdown headings and code blocks.
- **Rich Metadata:** Every chunk is tagged with its source URL, page title, and section title to ensure precise citations downstream.

### 2. The Retrieval Pipeline
```mermaid
graph TD
    Q[User Query] --> B[BM25 keyword search]
    Q --> V[ChromaDB Semantic Search]
    
    B -->|Top 10| RRF[Reciprocal Rank Fusion]
    V -->|Top 10<br>all-MiniLM-L6-v2| RRF
    
    RRF -->|Top 20 Merged| CE[Cross-Encoder Reranker]
    CE -->|Top 5<br>ms-marco-MiniLM-L-6-v2| LLM[Groq LLaMA-3.1-8b-instant]
    
    LLM --> A[Grounded Answer + Citations]
```

- **Hybrid Search:** Combines dense vector search (`all-MiniLM-L6-v2` via ChromaDB) for semantic intent with sparse keyword search (`rank-bm25`) for exact terminology matches.
- **Reciprocal Rank Fusion (RRF):** Mathematically merges sparse and dense rankings without score-scale bias.
- **Cross-Encoder Reranking:** The most critical quality lever. A local `ms-marco` cross-encoder evaluates the exact relationship between the query and the top 20 candidate chunks, promoting the top 5 to the LLM context window.

### 3. Generation & Grounding
- **Lightning Inference:** Powered by Groq's LPU running `llama-3.1-8b-instant` for ultra-low latency.
- **Zero-Hallucination Policy:** Prompting is strictly constrained. If the retrieved context does not contain the answer, the system defaults to "I don't know."
- **Traceability:** Every response includes exact source URLs mapping back to the ingested documentation.

---

## 📊 Evaluation & MLOps

You cannot improve what you cannot measure. This project treats prompt engineering and retrieval as a software engineering problem:

| Eval Tier | Strategy | Purpose |
|---|---|---|
| **Lightweight Evals** | Deterministic substring/citation matching (`scripts/run_eval.py`). | Runs locally in seconds and in CI to catch severe regressions immediately. |
| **Full Ragas Matrix** | LLM-as-a-Judge via `ragas` (`scripts/run_eval_ragas.py`). | Measures `faithfulness`, `answer_relevancy`, `context_precision`, and `context_recall`. Run on demand against a curated dataset of 35 Q&A pairs. |

All evaluation artifacts are automatically logged to `evals/eval_results.json`.

---

## 🛠 Tech Stack

- **Core:** Python 3.12, FastAPI, Streamlit
- **AI/ML:** LangChain, SentenceTransformers, HuggingFace Cross-Encoders
- **Vector/Search:** ChromaDB, `rank-bm25`
- **Inference:** Groq API (LLaMA 3)
- **Tooling:** Pytest, Ruff (Lint/Format), GitHub Actions (CI/CD), Docker / Docker Compose

---

## 💻 Quickstart

Get the system running locally in under 5 minutes:

### 1. Installation
```bash
git clone https://github.com/<your-username>/devdocs-rag.git
cd devdocs-rag

python -m venv .venv
source .venv/bin/activate        # Linux/Mac
# .venv\Scripts\activate         # Windows

pip install -e .[dev,eval]
```

### 2. Configuration
Copy the environment template and add your [Groq API Key](https://console.groq.com/keys):
```bash
cp .env.example .env
```

### 3. Build the Knowledge Base
```bash
python scripts/run_ingest.py     # Crawl & normalize documentation
python scripts/run_index.py      # Chunk, embed, and load into ChromaDB
```

### 4. Run the Application
You can run the FastAPI backend and Streamlit frontend separately, or via Docker Compose:

**Local dev:**
```bash
# Terminal 1: Backend
uvicorn src.rag_app.main:app --reload

# Terminal 2: Frontend
streamlit run streamlit_app.py
```

**Docker:**
```bash
docker-compose up --build
```

---

## 📡 API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Application liveness check |
| `GET` | `/ready` | Application readiness (verifies index & API keys) |
| `POST` | `/ask` | Primary RAG endpoint |

**Example Request:**
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I declare query parameters in FastAPI?"}'
```

**Example Response:**
```json
{
  "answer": "Query parameters are declared as function arguments that are not part of the path parameters...",
  "citations": [
    { "source_url": "https://fastapi.tiangolo.com/tutorial/query-params/", "section": "Query Parameters" }
  ]
}
```

---

## 👨‍💻 Author

Built as a demonstration of production-ready AI engineering, focusing on retrieval quality, quantitative evaluation, and robust software architecture.

Feel free to open issues or PRs if you'd like to extend the corpus!

---
*License: MIT*
