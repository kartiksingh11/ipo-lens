"""IPO Lens UI: upload a DRHP, then ask questions and get answers with page citations.

Run:  streamlit run app.py
"""

from pathlib import Path

import streamlit as st

from ingest import get_db, ingest
from rag import LLM_NAME, answer
from store import index

UPLOAD_DIR = Path("data/uploads")

st.set_page_config(page_title="IPO Lens", page_icon="📄", layout="wide")
st.title("📄 IPO Lens")
st.caption(f"Ask questions about an IPO DRHP. Answers cite PDF pages. Model: {LLM_NAME}")


def indexed_docs() -> dict[str, int]:
    """Documents whose chunks are all embedded, with their page counts."""
    rows = get_db().execute(
        "SELECT doc, COUNT(DISTINCT page) FROM chunks GROUP BY doc "
        "HAVING SUM(embedding IS NULL) = 0").fetchall()
    return dict(rows)


# ---------- sidebar: upload + pick a document ----------
with st.sidebar:
    st.header("Document")
    upload = st.file_uploader("Upload a DRHP (PDF)", type="pdf")
    if upload and upload.name not in indexed_docs():
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        path = UPLOAD_DIR / upload.name
        path.write_bytes(upload.getbuffer())
        conn = get_db()
        with st.status(f"Indexing {upload.name}…", expanded=True) as status:
            n_pages, n_chunks = ingest(path, conn)
            st.write(f"Extracted {n_pages} pages → {n_chunks} chunks")
            bar = st.progress(0.0, text="Embedding chunks (a few minutes on CPU)…")
            index(conn, progress=lambda d, t: bar.progress(d / t, text=f"Embedded {d}/{t} chunks"))
            status.update(label=f"Indexed {upload.name}", state="complete", expanded=False)

    docs = indexed_docs()
    if not docs:
        st.info("Upload a DRHP PDF to begin.")
        st.stop()
    names = list(docs)
    default = names.index(upload.name) if upload and upload.name in names else 0
    doc = st.selectbox("Ask about", names, index=default)
    st.caption(f"{docs[doc]} pages indexed")
    if st.button("Clear chat"):
        st.session_state.history = []

# ---------- chat ----------
st.session_state.setdefault("history", [])


def show(result: dict) -> None:
    st.markdown(result["answer"])
    if result["invalid_citations"]:
        st.warning(f"Cited page(s) {result['invalid_citations']} were not in the retrieved "
                   "context. Treat this answer with caution.")
    elif result["cited_pages"]:
        st.caption("Cited pages: " + ", ".join(f"p.{p}" for p in result["cited_pages"]))
    st.markdown("**Sources** (what the model read, best match first)")
    for s in result["sources"]:
        mark = "✅ cited" if s["page"] in result["cited_pages"] else ""
        with st.expander(f"Page {s['page']}  {mark}"):
            st.text(s["text"])


for item in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(item["question"])
    with st.chat_message("assistant"):
        show(item)

if question := st.chat_input(f"Ask about {doc}, e.g. What are the objects of the issue?"):
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the document and writing an answer…"):
                result = answer(question, doc=doc)
        except Exception as e:  # Groq/Ollama down, bad key, rate limit after retries
            st.error(f"Could not get an answer: {e}")
            st.stop()
        show(result)
    st.session_state.history.append(result)
