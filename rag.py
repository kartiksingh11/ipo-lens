"""Answer a question about a DRHP from retrieved passages, then check the answer.

Usage:
    python rag.py nlc_dhrp.pdf "Who are the promoters?"
"""

import json
import sys
import time
from contextlib import closing
from datetime import datetime

from checks import cited_pages, unsupported_claims, unsupported_numbers
from config import LOG_PATH, USE_QUERY_REWRITING
from db import get_db
from llm import LLM_NAME, chat
from retrieve import expand, rewrite_query, search

NOT_FOUND = "Not found in the document."

SYSTEM_PROMPT = f"""You are IPO Lens, an assistant that answers questions about an IPO offer document (DRHP).

Rules:
1. Answer ONLY using the CONTEXT below. Do not use outside knowledge, even if you know the company.
2. Put a citation right after each fact, in exactly this format: (page X). X must be the number from
   the "=== page X | section ===" header above that passage. Ignore page numbers printed inside the text.
3. The document may word things differently from the question. Use the section name to understand
   what a passage is about.
4. If the CONTEXT does not contain the answer, reply exactly: "{NOT_FOUND}"
5. Copy numbers, amounts and names exactly as written. Do not calculate or estimate new figures.
6. In tables, match the row and the column (for example the year) before quoting a figure.
7. Be concise. Use a short list when the answer has several items."""


def build_context(passages: list[dict]) -> str:
    return "\n\n".join(f"=== page {p['page']} | {p['section']} ===\n{p['text']}" for p in passages)


def check_answer(question: str, answer: str, passages: list[dict]) -> tuple[dict, int]:
    """Run every check and return (results, tokens used)."""
    cited = cited_pages(answer)
    retrieved = {p["page"] for p in passages}
    # Compare with the cited pages, or with everything retrieved if nothing was cited.
    source = build_context([p for p in passages if p["page"] in cited] or passages)
    claims, tokens = unsupported_claims(answer, source)
    return {
        "cited_pages": cited,
        "invalid_citations": [p for p in cited if p not in retrieved],
        "unsupported_numbers": unsupported_numbers(answer, f"{source}\n{question}"),
        "unsupported_claims": claims,
    }, tokens


def log_request(result: dict) -> None:
    """Append one JSON line per question: timings, tokens and check results."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {k: v for k, v in result.items() if k not in ("sources", "answer")}
    record["time"] = datetime.now().isoformat(timespec="seconds")
    record["retrieved_pages"] = [p["page"] for p in result["sources"]]
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def answer(question: str, doc: str) -> dict:
    """Run the full pipeline for one question."""
    start = time.perf_counter()
    with closing(get_db()) as conn:
        queries, rewrite_tokens = rewrite_query(question) if USE_QUERY_REWRITING else ([question], 0)
        passages = expand(search(question, doc, conn, queries=queries), conn)
    retrieved_at = time.perf_counter()

    reply = chat([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"CONTEXT:\n{build_context(passages)}\n\nQUESTION: {question}"},
    ])
    answered_at = time.perf_counter()

    not_found = NOT_FOUND.lower().rstrip(".") in reply.text.lower()
    checks = {"cited_pages": [], "invalid_citations": [], "unsupported_numbers": [], "unsupported_claims": []}
    check_tokens = 0
    if not not_found:
        checks, check_tokens = check_answer(question, reply.text, passages)

    result = {
        "question": question, "doc": doc, "queries": queries,
        "answer": reply.text, "not_found": not_found, **checks,
        "sources": passages,
        "tokens": rewrite_tokens + reply.tokens + check_tokens,
        "seconds": {
            "retrieve": round(retrieved_at - start, 2),
            "answer": round(answered_at - retrieved_at, 2),
            "check": round(time.perf_counter() - answered_at, 2),
        },
    }
    log_request(result)
    return result


if __name__ == "__main__":
    document, *questions = sys.argv[1:]
    print(f"Answer model: {LLM_NAME}")
    for q in questions:
        r = answer(q, document)
        print(f"\nQ: {q}\n{r['answer']}\n")
        for key in ("queries", "cited_pages", "invalid_citations", "unsupported_numbers",
                    "unsupported_claims", "tokens", "seconds"):
            print(f"{key:>20}: {r[key]}")
