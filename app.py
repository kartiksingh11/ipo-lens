"""IPO Lens UI: ask questions about a DRHP, see how the pipeline works, or generate a cited research report.

Run:  streamlit run app.py
"""

from contextlib import closing
from pathlib import Path

import streamlit as st
from groq import RateLimitError

from analysis import Analysis, Point, analyse, load_analysis
from config import EMBED_MODEL, UPLOAD_DIR
from db import get_db
from ingest import ingest, ingest_images
from llm import LLM_NAME
from rag import answer
from report import DISCLAIMER, periods, save_report
from retrieve import compare
from store import embed, index, indexed_docs, load_vectors
from viewer import page_image

EXAMPLES = {
    "nlc_dhrp.pdf": [
        ("Text", "What are the objects of the offer?"),
        ("Number", "What is the size of the fresh issue?"),
        ("Table", "What was the proforma Net Debt/EBITDA ratio in Fiscal 2025?"),
        ("Chart", "What is the weighted average tariff for FDRE round-the-clock (RTC) tenders?"),
        ("Not in the document", "What is the grey market premium of this IPO?"),
    ],
}
DEFAULT_EXAMPLES = [
    ("Text", "What are the objects of the offer?"),
    ("Number", "How much of the net proceeds will be used to repay borrowings?"),
    ("Not in the document", "What is the grey market premium of this IPO?"),
]

st.set_page_config(page_title="IPO Lens", page_icon="📄", layout="wide")
st.title("📄 IPO Lens")
st.caption(f"Ask a 500-page IPO prospectus anything, and see the page that proves the answer. Model: {LLM_NAME}")


def list_docs() -> dict[str, int]:
    with closing(get_db()) as conn:
        return indexed_docs(conn)


@st.cache_resource(show_spinner="Loading the search index (only the first time)…")
def warm_up() -> None:
    """Load the vectors and the embedding model once, so that the first question is not slow."""
    with closing(get_db()) as conn:
        load_vectors(conn)
    embed(["warm up"])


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


cached_page_image = st.cache_data(page_image, max_entries=50)


def explain_error(e: Exception) -> str:
    if isinstance(e, ConnectionError):
        return "Search needs Ollama, which is not running. Open the Ollama app and try again."
    if isinstance(e, RateLimitError):
        return ("The free Groq limit is used up for now. Try again later. "
                "The search comparison under “How it works” does not need Groq.")
    return f"Something went wrong: {e}"


def show_checks(result: dict) -> None:
    """Show the result of each automatic check in one row."""
    if result["not_found"]:
        st.info("**Refused to guess.** The retrieved pages do not contain the answer.")
        return
    claims = result["unsupported_claims"]
    checks = [
        ("Cited pages were retrieved", bool(result["cited_pages"]) and not result["invalid_citations"]),
        ("Figures are in the source", not result["unsupported_numbers"]),
        ("Claims are supported", None if claims is None else not claims),
    ]
    for column, (name, passed) in zip(st.columns(len(checks)), checks):
        column.markdown({True: "✅", False: "⚠️", None: "➖"}[passed] + f" {name}" + (" (not run)" if passed is None else ""))


def show_cited_pages(result: dict) -> None:
    """Show the cited PDF pages with the supporting words highlighted."""
    pages = [p for p in result["cited_pages"] if p not in result["invalid_citations"]][:3]
    images = {p: cached_page_image(result["doc"], p, result["answer"]) for p in pages}
    images = {p: image for p, image in images.items() if image}
    if images:
        with st.expander("See the proof in the PDF", expanded=True):
            for tab, (page, image) in zip(st.tabs([f"Page {p}" for p in images]), images.items()):
                tab.image(image, caption=f"{result['doc']}, page {page}. Matching words are highlighted, except inside charts.")


def describe_ranks(ranks: dict) -> str:
    return " · ".join(f"{name} search: " + (f"#{rank}" if rank else "not found") for name, rank in ranks.items())


def show_answer(result: dict) -> None:
    """Show an answer, its checks, the cited PDF pages and the passages it was based on."""
    st.markdown(result["answer"])
    show_checks(result)
    if result["invalid_citations"]:
        st.warning(f"Cited pages that were not retrieved: {result['invalid_citations']}")
    if result["unsupported_numbers"]:
        st.warning("Figures not found in the source: " + ", ".join(result["unsupported_numbers"]))
    if result["unsupported_claims"]:
        st.warning("Statements the source may not support:\n- " + "\n- ".join(result["unsupported_claims"]))
    if any("image" in s["types"] and s["page"] in result["cited_pages"] for s in result["sources"]):
        st.info("This answer uses a chart read by a vision model. Verify the values on the cited page.")
    show_cited_pages(result)
    st.markdown("**Sources** (what the model read, best match first)")
    for s in result["sources"]:
        mark = "✅ cited" if s["page"] in result["cited_pages"] else ""
        with st.expander(f"Page {s['page']} · {s['section'].title()} · {', '.join(s['types'])}  {mark}"):
            st.caption(describe_ranks(s["ranks"]).capitalize())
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
                st.error(f"Could not finish the analysis. {explain_error(e)}")
            bar.empty()
    if saved:
        show_analysis(saved)


def how_it_works_page(doc: str) -> None:
    """Explain the pipeline and its results, with a live search comparison that makes no LLM call."""
    st.subheader("The problem")
    st.markdown("An IPO prospectus (DRHP) is a legal document of 500+ pages. Keyword search misses the meaning, and a chatbot "
                "may invent figures. IPO Lens answers from the document only, and shows the page that proves it.")

    st.subheader("Results on 46 hand-labelled questions, 3 DRHPs, 1,609 pages")
    for column, (name, value, note) in zip(st.columns(3), [
            ("Right page retrieved", "98%", "42 of 43 answerable questions"),
            ("Correct answers", "93%", "43 of 46 questions"),
            ("Cited a page it had not read", "0", "checked in code on every answer")]):
        column.metric(name, value)
        column.caption(note)
    st.caption("The logged run scored 42 of 46. One more answer was correct but used a spelling the labels did not accept.")

    st.subheader("From PDF to answer")
    st.markdown(f"""
1. **Read:** extract text and tables from every page, and have a vision model describe the charts.
2. **Split:** cut the text into small chunks. Each keeps its page and section, and never crosses a page.
3. **Index:** store embeddings (`{EMBED_MODEL}`, run locally) and a keyword index in one SQLite file.
4. **Search twice:** by meaning (embeddings) and by exact words (BM25), then merge with Reciprocal Rank Fusion.
5. **Add context:** include the text around each hit, so a heading stays with its list.
6. **Answer:** the LLM may use only these passages. It must cite pages, or say “Not found in the document.”
7. **Check:** code verifies the cited pages and figures, and a second model reviews the claims.""")

    st.subheader("See hybrid search work")
    st.markdown("On the 15 answerable NLC questions, the right page was in the top 5 for **12** by meaning alone, "
                "**13** by exact words alone, and **all 15** combined.")
    st.caption("This comparison runs on this computer. No LLM call.")
    question = st.text_input("Question", "What are the objects of the offer?")
    if not question.strip():
        return
    try:
        with closing(get_db()) as conn:
            found = compare(question, doc, conn)
    except Exception as e:
        st.error(explain_error(e))
        return
    titles = {"meaning": "By meaning (embeddings)", "keywords": "By exact words (BM25)",
              "combined": "Combined (rank fusion)"}
    for column, (name, chunks) in zip(st.columns(3), found.items()):
        with column:
            st.markdown(f"**{titles[name]}**")
            for rank, c in enumerate(chunks, 1):
                with st.container(border=True):
                    st.markdown(f"**{rank}. Page {c['page']}** · {c['type']}")
                    st.caption(f"{c['section'].title()}: {' '.join(c['text'].split())[:140]}…")


def pick_example(doc: str) -> str | None:
    """Show example questions as buttons and return the one that was clicked."""
    st.markdown("**Try one:**")
    picked = None
    for kind, question in EXAMPLES.get(doc, DEFAULT_EXAMPLES):
        if st.button(f"{kind}: {question}"):
            picked = question
    return picked


def chat_page(doc: str) -> None:
    st.session_state.setdefault("history", [])
    if st.session_state.history and st.button("Clear chat"):
        st.session_state.history = []
    for item in st.session_state.history:
        with st.chat_message("user"):
            st.markdown(item["question"])
        with st.chat_message("assistant"):
            show_answer(item)

    example = None if st.session_state.history else pick_example(doc)
    if question := st.chat_input(f"Ask about {doc}") or example:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching the document and checking the answer…"):
                    result = answer(question, doc)
            except Exception as e:
                st.error(explain_error(e))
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
    first = upload.name if upload else next(iter(EXAMPLES))
    default = names.index(first) if first in names else 0
    doc = st.selectbox("Ask about", names, index=default)
    st.caption(f"{docs[doc]} pages indexed")
    view = st.radio("View", ["Ask questions", "How it works", "IPO analysis"])

# ---------- main area ----------
try:
    warm_up()
except ConnectionError as e:
    st.warning(explain_error(e))
if view == "Ask questions":
    chat_page(doc)
elif view == "How it works":
    how_it_works_page(doc)
else:
    analysis_page(doc)
