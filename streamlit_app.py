"""
Dev Docs RAG — Streamlit Frontend
"""

from __future__ import annotations

import requests
import streamlit as st

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Dev Docs RAG",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE = "http://localhost:8000"

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Dark gradient background */
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #141432 50%, #1a1a4e 100%);
        color: #e2e8f0;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: rgba(15, 12, 41, 0.9);
        border-right: 1px solid rgba(99, 102, 241, 0.2);
    }

    /* Chat messages */
    .stChatMessage {
        background: rgba(255,255,255,0.04) !important;
        border: 1px solid rgba(99,102,241,0.15) !important;
        border-radius: 12px !important;
        padding: 1rem !important;
        margin-bottom: 0.75rem !important;
    }

    /* User bubble */
    [data-testid="stChatMessage"][data-role="user"] {
        background: rgba(99, 102, 241, 0.12) !important;
        border-color: rgba(99, 102, 241, 0.35) !important;
    }

    /* Input box */
    .stChatInput textarea {
        background: rgba(255,255,255,0.06) !important;
        border: 1px solid rgba(99,102,241,0.4) !important;
        color: #e2e8f0 !important;
        border-radius: 12px !important;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(99,102,241,0.2);
        border-radius: 10px;
        padding: 0.75rem;
    }

    /* Citation pills */
    .citation-pill {
        display: inline-block;
        background: rgba(99,102,241,0.18);
        border: 1px solid rgba(99,102,241,0.4);
        border-radius: 20px;
        padding: 3px 12px;
        font-size: 0.78rem;
        color: #a5b4fc;
        margin: 2px 3px;
        text-decoration: none;
    }
    .citation-pill:hover {
        background: rgba(99,102,241,0.35);
        color: #c7d2fe;
    }

    /* Status badge */
    .badge-ready {
        background: rgba(16, 185, 129, 0.15);
        border: 1px solid rgba(16, 185, 129, 0.4);
        color: #6ee7b7;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.8rem;
    }
    .badge-not-ready {
        background: rgba(239, 68, 68, 0.15);
        border: 1px solid rgba(239, 68, 68, 0.4);
        color: #fca5a5;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.8rem;
    }

    h1 { color: #e2e8f0 !important; }
    h2, h3 { color: #c7d2fe !important; }

    /* Hide default footer */
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Session state ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "api_status" not in st.session_state:
    st.session_state.api_status = None
if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = None


# ── Helper: API calls ─────────────────────────────────────────────────────────
def get_api_status() -> dict:
    try:
        r = requests.get(f"{API_BASE}/ready", timeout=5)
        return r.json()
    except Exception:
        return {"status": "unreachable", "reason": "API server is not running", "chunk_count": 0}


def ask_question(question: str) -> dict:
    r = requests.post(f"{API_BASE}/ask", json={"question": question}, timeout=60)
    r.raise_for_status()
    return r.json()


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔍 Dev Docs RAG")
    st.markdown(
        "Ask questions about **FastAPI** documentation and get "
        "accurate answers with source citations."
    )
    st.markdown("---")

    # API Status
    st.markdown("### ⚡ API Status")
    if st.button("Refresh Status", use_container_width=True):
        st.session_state.api_status = get_api_status()

    if st.session_state.api_status is None:
        st.session_state.api_status = get_api_status()

    status_data = st.session_state.api_status
    status = status_data.get("status", "unknown")
    chunk_count = status_data.get("chunk_count", 0)
    reason = status_data.get("reason", "")

    if status == "ready":
        st.markdown('<span class="badge-ready">● Ready</span>', unsafe_allow_html=True)
    elif status == "unreachable":
        st.markdown('<span class="badge-not-ready">● Offline</span>', unsafe_allow_html=True)
        st.warning("Start the API: `uvicorn rag_app.main:app --reload`", icon="⚠️")
    else:
        st.markdown('<span class="badge-not-ready">● Not Ready</span>', unsafe_allow_html=True)
        st.caption(reason)

    if chunk_count:
        st.metric("Indexed Chunks", f"{chunk_count:,}")

    st.markdown("---")

    # Stats
    st.markdown("### 📊 Session Stats")
    total_turns = len([m for m in st.session_state.messages if m["role"] == "user"])
    st.metric("Questions Asked", total_turns)

    st.markdown("---")

    # Example questions
    st.markdown("### 💡 Example Questions")
    example_questions = [
        "How do I declare query parameters?",
        "How does dependency injection work?",
        "How do I handle file uploads?",
        "How do I add CORS to FastAPI?",
        "How do I use OAuth2 with JWT?",
        "How do I write async endpoints?",
        "How do I use background tasks?",
    ]
    for q in example_questions:
        if st.button(q, key=f"eg_{q}", use_container_width=True):
            st.session_state.pending_question = q

    st.markdown("---")
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.caption("FastAPI Docs · Groq LLM · ChromaDB · BM25 + RRF")


# ── Main area ─────────────────────────────────────────────────────────────────
st.markdown("# 🔍 FastAPI Docs Assistant")
st.markdown(
    "Powered by **hybrid retrieval** (BM25 + semantic search) · "
    "**cross-encoder re-ranking** · **Groq LLaMA-3** generation"
)
st.markdown("---")

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"], unsafe_allow_html=True)
        if message.get("citations"):
            with st.expander("📚 Sources", expanded=False):
                seen_urls: set[str] = set()
                for c in message["citations"]:
                    url = c.get("source_url", "")
                    if url and url not in seen_urls:
                        seen_urls.add(url)
                        title = c.get("page_title", "Link")
                        section = c.get("section_title", "")
                        label = f"{title} › {section}" if section else title
                        st.markdown(
                            f'<a class="citation-pill" href="{url}" target="_blank">🔗 {label}</a>',
                            unsafe_allow_html=True,
                        )

# Handle pending question from sidebar example buttons
pending = st.session_state.pop("pending_question", None)

# Chat input
prompt = st.chat_input("Ask anything about FastAPI…") or pending

if prompt:
    # Append and display user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        placeholder.markdown("⏳ Retrieving and reasoning…")

        try:
            data = ask_question(prompt)
            answer = data.get("answer", "No answer provided.")
            citations = data.get("citations", [])

            # Render answer
            placeholder.markdown(answer)

            # Build citation display
            if citations:
                with st.expander("📚 Sources", expanded=True):
                    seen_urls_disp: set[str] = set()
                    for c in citations:
                        url = c.get("source_url", "")
                        if url and url not in seen_urls_disp:
                            seen_urls_disp.add(url)
                            title = c.get("page_title", "Link")
                            section = c.get("section_title", "")
                            label = f"{title} › {section}" if section else title
                            st.markdown(
                                f'<a class="citation-pill" href="{url}" target="_blank">'
                                f"🔗 {label}</a>",
                                unsafe_allow_html=True,
                            )

            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "citations": citations}
            )

        except requests.exceptions.ConnectionError:
            err = "❌ Cannot connect to the API. Is `uvicorn rag_app.main:app --reload` running?"
            placeholder.warning(err)
            st.session_state.messages.append({"role": "assistant", "content": err})
        except requests.exceptions.HTTPError as exc:
            err = f"❌ API error {exc.response.status_code}: {exc.response.text}"
            placeholder.error(err)
            st.session_state.messages.append({"role": "assistant", "content": err})
        except Exception as exc:
            err = f"❌ Unexpected error: {exc}"
            placeholder.error(err)
            st.session_state.messages.append({"role": "assistant", "content": err})
