"""IPO Lens UI: upload a DRHP, ask questions about it, or generate a cited research report.

Run:  streamlit run app.py
"""

from contextlib import closing
from pathlib import Path

import streamlit as st

from analysis import Analysis, Point, analyse, load_analysis
from config import UPLOAD_DIR
from db import get_db
from ingest import ingest, ingest_images
from llm import LLM_NAME
from rag import answer
from report import DISCLAIMER, periods, save_report
from store import index, indexed_docs

st.set_page_config(page_title="IPO Lens", page_icon="📄", layout="wide")
st.title("📄 IPO Lens")
st.caption(f"Ask questions about an IPO DRHP. Answers cite PDF pages. Model: {LLM_NAME}")


def list_docs() -> dict[str, int]:
    with closing(get_db()) as conn:
        return indexed_docs(conn)


def add_document(upload) -> None:
    """Save an uploaded PDF, extract its content and index it, showing progress."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    path = UPLOAD_DIR / Path(upload.name).name
    path.write_bytes(upload.getbuffer())
    with st.status(f"Indexing {path.name}…", expanded=True) as status, closing(get_db()) as conn:
        bar = st.progress(0.0)
        counts = ingest(path, conn, lambda d, t: bar.progress(d / t, text=f"Reading page {d}/{t}"))
        st.write(f"{counts['pages']} pages → {counts['text']} text chunks, {counts['tables']} tables")
        _, pending = ingest_images(path, conn, lambda d, t: bar.progress(d / t, text=f"Describing image {d}/{t}"))
        if pending:
            st.write(f"{pending} image pages left. Continue with: python ingest.py \"{path}\" --images")
        index(conn, lambda d, t: bar.progress(d / t, text=f"Embedding chunk {d}/{t}"))
        status.update(label=f"Indexed {path.name}", state="complete", expanded=False)


def show_answer(result: dict) -> None:
    """Show an answer, its warnings and the passages it was based on."""
    st.markdown(result["answer"])
    if result["invalid_citations"]:
        st.warning(f"Cited pages that were not retrieved: {result['invalid_citations']}")
    if result["unsupported_numbers"]:
        st.warning("Figures not found in the source: " + ", ".join(result["unsupported_numbers"]))
    if result["unsupported_claims"]:
        st.warning("Statements the source may not support:\n- " + "\n- ".join(result["unsupported_claims"]))
    if result["unsupported_claims"] is None:
        st.caption("The claim check could not run for this answer.")
    if any("image" in s["types"] and s["page"] in result["cited_pages"] for s in result["sources"]):
        st.info("This answer uses a chart read by a vision model. Verify the values on the cited page.")
    if result["cited_pages"]:
        st.caption("Cited pages: " + ", ".join(f"p.{p}" for p in result["cited_pages"]))
    st.markdown("**Sources** (what the model read, best match first)")
    for s in result["sources"]:
        mark = "✅ cited" if s["page"] in result["cited_pages"] else ""
        with st.expander(f"Page {s['page']} · {s['section'].title()} · {', '.join(s['types'])}  {mark}"):
            st.text(s["text"])


def show_points(points: list[Point]) -> None:
    st.markdown("\n".join(f"- {p.text} *(page {p.page})*" for p in points) or "Nothing found.")


def show_analysis(a: Analysis) -> None:
    """Show a saved analysis, with a button to download it as a PDF."""
    st.caption(f"Created {a.created}. {DISCLAIMER}")
    if a.dropped:
        st.caption(f"{a.dropped} generated statements were removed because the cited page did not support them.")
    path = save_report(a)
    st.download_button("Download PDF report", path.read_bytes(), file_name=path.name, mime="application/pdf")

    left, right = st.columns(2)
    with left:
        st.subheader("Strengths")
        show_points(a.summary.strengths)
    with right:
        st.subheader("Concerns")
        show_points(a.summary.concerns)

    st.subheader("Financial overview")
    st.table([{"Metric": m.name, "Unit": m.unit, **{p: m.values.get(p, "-") for p in periods(a)},
               "Page": m.page} for m in a.metrics])
    st.markdown("\n".join(f"- {t}" for t in a.trends))

    st.subheader("Points to investigate")
    for flag in a.flags:
        with st.expander(f"{flag.title} (page {flag.page})"):
            st.markdown(f"**Evidence:** {flag.evidence}")
            st.markdown(f"**Why it may matter:** {flag.significance}")

    for title, points in a.sections.items():
        st.subheader(title)
        show_points(points)
    st.subheader("Open questions")
    st.markdown("\n".join(f"- {q}" for q in a.summary.questions))


def analysis_page(doc: str) -> None:
    with closing(get_db()) as conn:
        saved = load_analysis(doc, conn)
        if st.button("Run again" if saved else "Analyse this IPO", help="Takes a few minutes on the free tier"):
            bar = st.progress(0.0)
            try:
                saved = analyse(doc, conn, lambda d, t, name: bar.progress(d / t, text=f"{name} ({d}/{t})"))
            except Exception as e:
                st.error(f"Could not finish the analysis: {e}")
            bar.empty()
    if saved:
        show_analysis(saved)


def chat_page(doc: str) -> None:
    if st.button("Clear chat"):
        st.session_state.history = []
    st.session_state.setdefault("history", [])
    for item in st.session_state.history:
        with st.chat_message("user"):
            st.markdown(item["question"])
        with st.chat_message("assistant"):
            show_answer(item)

    if question := st.chat_input(f"Ask about {doc}, e.g. What are the objects of the offer?"):
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching the document and checking the answer…"):
                    result = answer(question, doc)
            except Exception as e:
                st.error(f"Could not get an answer: {e}")
                st.stop()
            show_answer(result)
        st.session_state.history.append(result)


# ---------- sidebar: upload and pick a document ----------
with st.sidebar:
    st.header("Document")
    upload = st.file_uploader("Upload a DRHP (PDF)", type="pdf")
    if upload and upload.name not in list_docs():
        add_document(upload)
    docs = list_docs()
    if not docs:
        st.info("Upload a DRHP PDF to begin.")
        st.stop()
    names = list(docs)
    default = names.index(upload.name) if upload and upload.name in names else 0
    doc = st.selectbox("Ask about", names, index=default)
    st.caption(f"{docs[doc]} pages indexed")
    view = st.radio("View", ["Ask questions", "IPO analysis"])

# ---------- main area ----------
if view == "Ask questions":
    chat_page(doc)
else:
    analysis_page(doc)
