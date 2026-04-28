import streamlit as st
import requests
import uuid
from datetime import datetime
from pathlib import Path

API_BASE = "http://127.0.0.1:8000"

# Bypass corporate proxy and SSL verification for local backend
_SESSION = requests.Session()
_SESSION.verify = False
_SESSION.trust_env = False  # ignore HTTP_PROXY / HTTPS_PROXY env vars

st.set_page_config(
    page_title="HR Assistant",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session state ─────────────────────────────────────────────────────────────
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
if "use_rag" not in st.session_state:
    st.session_state.use_rag = True


# ── Helpers ───────────────────────────────────────────────────────────────────
def api_health() -> tuple[dict, str]:
    try:
        r = _SESSION.get(f"{API_BASE}/health", timeout=5)
        return (r.json() if r.ok else {}), ""
    except Exception as e:
        return {}, str(e)


def send_message(message: str) -> dict:
    payload = {
        "message": message,
        "session_id": st.session_state.session_id,
        "use_rag": st.session_state.use_rag,
        "history": [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages[-10:]
        ],
    }
    r = _SESSION.post(f"{API_BASE}/chat", json=payload, timeout=120)
    r.raise_for_status()
    return r.json()


def upload_document(file, doc_type: str) -> dict:
    r = _SESSION.post(
        f"{API_BASE}/documents/upload",
        files={"file": (file.name, file.getvalue(), file.type)},
        data={"doc_type": doc_type},
        timeout=60,
    )
    r.raise_for_status()
    return r.json()


def clear_session():
    _SESSION.delete(f"{API_BASE}/chat/session/{st.session_state.session_id}", timeout=5)
    st.session_state.messages = []
    st.session_state.session_id = str(uuid.uuid4())


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("HR Assistant")
    st.caption("Powered by LLaMA + ChromaDB")

    st.divider()

    # Health status
    health, err = api_health()
    if health:
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Model", "✅ Ready" if health.get("model_loaded") else "⏳ Loading")
        with col2:
            st.metric("Docs", health.get("document_count", 0))
        if health.get("chroma_ready"):
            st.success("Vector DB connected")
        else:
            st.warning("Vector DB not ready")
    else:
        st.error("Backend offline — start the FastAPI server")
        if err:
            st.caption(f"Error: {err}")

    st.divider()

    # RAG toggle
    st.session_state.use_rag = st.toggle(
        "Use Document Context (RAG)",
        value=st.session_state.use_rag,
        help="Retrieve relevant policy chunks before answering",
    )

    st.divider()

    # Document upload
    st.subheader("Upload HR Documents")
    doc_type = st.selectbox(
        "Document type",
        ["policy", "handbook", "procedure", "benefits", "compliance"],
    )
    uploaded_file = st.file_uploader(
        "Upload .txt, .md, or .pdf",
        type=["txt", "md", "pdf"],
    )
    if uploaded_file and st.button("Index Document", use_container_width=True):
        with st.spinner("Indexing…"):
            try:
                result = upload_document(uploaded_file, doc_type)
                st.success(f"Added {result['chunks_added']} chunks from {result['filename']}")
            except Exception as e:
                st.error(f"Upload failed: {e}")

    st.divider()

    # Session controls
    st.subheader("Session")
    st.caption(f"ID: `{st.session_state.session_id[:8]}…`")
    if st.button("Clear Conversation", use_container_width=True):
        clear_session()
        st.rerun()


# ── Main chat area ─────────────────────────────────────────────────────────────
st.title("HR Assistant")
st.caption("Ask me about policies, leave, benefits, onboarding, and more.")

# Render chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"Sources ({len(msg['sources'])})"):
                for src in msg["sources"]:
                    st.markdown(f"**{src['source']}** (score: {src['score']:.2f})")
                    st.caption(src["content"][:300] + "…" if len(src["content"]) > 300 else src["content"])

# Chat input
if prompt := st.chat_input("Ask an HR question…"):
    # Show user message immediately
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Get bot response
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                response = send_message(prompt)
                answer = response["answer"]
                sources = response.get("sources", [])

                st.markdown(answer)

                if sources:
                    with st.expander(f"Sources ({len(sources)})"):
                        for src in sources:
                            st.markdown(f"**{src['source']}** (score: {src['score']:.2f})")
                            st.caption(
                                src["content"][:300] + "…"
                                if len(src["content"]) > 300
                                else src["content"]
                            )

                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": sources}
                )

            except requests.exceptions.ConnectionError:
                st.error("Cannot reach the backend. Make sure the FastAPI server is running on port 8000.")
            except Exception as e:
                st.error(f"Error: {e}")
