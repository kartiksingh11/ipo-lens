"""Find the passages that answer a question:
hybrid search -> rank fusion -> add surrounding text.
Query rewriting and reranking are optional steps, switched on in config.py.

Usage:
    python retrieve.py nlc_dhrp.pdf "What are the objects of the offer?"
"""

import json
import logging
import sqlite3
import sys
from contextlib import closing
from functools import lru_cache

from groq import APIError

from config import (CANDIDATES, HELPER_MODEL, MAX_CONTEXT_CHARS, MODEL_DIR, RERANK_MODEL,
                    RERANK_POOL, RRF_K, TOP_K, USE_QUERY_REWRITING, USE_RERANKER)
from db import get_db
from llm import chat
from store import dense_search, keyword_search

log = logging.getLogger(__name__)

REWRITE_PROMPT = """You help search an Indian IPO prospectus (DRHP).
Rewrite the user's question as one short search query in the formal wording a DRHP uses, adding
synonyms or technical terms that the document may use instead. Keep the meaning.
Do not add section numbers, names or figures, and do not answer the question.
Reply as JSON: {"query": "..."}"""


def rewrite_query(question: str) -> tuple[list[str], int]:
    """Return the question plus a rewritten version, and the tokens used.
    Falls back to the question alone if the model fails."""
    try:
        reply = chat([{"role": "system", "content": REWRITE_PROMPT},
                      {"role": "user", "content": question}], model=HELPER_MODEL, json_mode=True)
        return [question, str(json.loads(reply.text)["query"])], reply.tokens
    except (APIError, ValueError, KeyError, TypeError) as e:
        log.warning("Query rewriting skipped: %s", e)
        return [question], 0


def fuse(rankings: list[list[int]]) -> list[int]:
    """Reciprocal Rank Fusion: merge ranked id lists into one, best first."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, 1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank)
    return sorted(scores, key=scores.get, reverse=True)


def load_chunks(ids: list[int], conn: sqlite3.Connection) -> list[dict]:
    """Load chunks in the order of `ids`."""
    columns = ("id", "doc", "page", "section", "type", "chunk_idx", "text", "content")
    rows = conn.execute(f"SELECT {', '.join(columns)} FROM chunks "
                        f"WHERE id IN ({','.join('?' * len(ids))})", ids)
    by_id = {r[0]: dict(zip(columns, r)) for r in rows}
    return [by_id[i] for i in ids]


@lru_cache(maxsize=1)
def reranker():
    from flashrank import Ranker  # loaded only when reranking is switched on
    return Ranker(model_name=RERANK_MODEL, cache_dir=str(MODEL_DIR), max_length=256, log_level="WARNING")


def rerank(question: str, chunks: list[dict]) -> list[dict]:
    """Reorder chunks by how well a cross-encoder thinks they match the question."""
    from flashrank import RerankRequest
    passages = [{"id": i, "text": f"{c['section']}\n{c['text']}"} for i, c in enumerate(chunks)]
    ranked = reranker().rerank(RerankRequest(query=question, passages=passages))
    return [chunks[r["id"]] for r in ranked]


def best_rank(chunk_id: int, rankings: list[list[int]]) -> int | None:
    """Return the chunk's best position in some ranked lists, or None if it is in none of them."""
    return min((r.index(chunk_id) + 1 for r in rankings if chunk_id in r), default=None)


def search(question: str, doc: str, conn: sqlite3.Connection, k: int = TOP_K,
           queries: list[str] | None = None, use_reranker: bool = USE_RERANKER,
           sections: tuple[str, ...] = ()) -> list[dict]:
    """Return the k best chunks for a question, optionally only from some sections."""
    rankings = []
    for query in queries or [question]:
        rankings.append(dense_search(query, conn, doc, CANDIDATES, sections))
        rankings.append(keyword_search(query, conn, doc, CANDIDATES, sections))
    chunks = load_chunks(fuse(rankings)[:RERANK_POOL], conn)
    for c in chunks:  # dense and keyword rankings alternate
        c["ranks"] = {"meaning": best_rank(c["id"], rankings[::2]), "keywords": best_rank(c["id"], rankings[1::2])}
    if use_reranker and chunks:
        chunks = rerank(question, chunks)
    return chunks[:k]


def compare(question: str, doc: str, conn: sqlite3.Connection, k: int = TOP_K) -> dict[str, list[dict]]:
    """Return the top k chunks of each search method and of both combined, to show what fusion adds."""
    dense = dense_search(question, conn, doc, CANDIDATES)
    keyword = keyword_search(question, conn, doc, CANDIDATES)
    lists = {"meaning": dense, "keywords": keyword, "combined": fuse([dense, keyword])}
    return {name: load_chunks(ids[:k], conn) for name, ids in lists.items()}


def expand(chunks: list[dict], conn: sqlite3.Connection) -> list[dict]:
    """Merge chunks into one passage per page, best page first. A text chunk brings the chunks
    before and after it; a table or image chunk brings its full content."""
    pages: dict[int, dict] = {}
    for c in chunks:
        page = pages.setdefault(c["page"], {"doc": c["doc"], "section": c["section"],
                                            "ranks": c.get("ranks", {}), "parts": {}})
        first, last = c["chunk_idx"], c["chunk_idx"]
        if c["type"] == "text":
            first, last = first - 1, last + 1
        rows = conn.execute(
            "SELECT type, chunk_idx, content FROM chunks "
            "WHERE doc = ? AND page = ? AND type = ? AND chunk_idx BETWEEN ? AND ?",
            (c["doc"], c["page"], c["type"], first, last))
        page["parts"].update({(kind, idx): content for kind, idx, content in rows})

    passages, total = [], 0
    for number, page in pages.items():
        # Text first, then tables and images, each in reading order.
        order = sorted(page["parts"], key=lambda key: (key[0] != "text", key))
        text = "\n".join(page["parts"][key] for key in order)
        if passages and total + len(text) > MAX_CONTEXT_CHARS:
            continue
        total += len(text)
        passages.append({"doc": page["doc"], "page": number, "section": page["section"],
                         "ranks": page["ranks"], "types": sorted({kind for kind, _ in page["parts"]}), "text": text})
    return passages


if __name__ == "__main__":
    document, question = sys.argv[1:3]
    with closing(get_db()) as conn:
        queries = rewrite_query(question)[0] if USE_QUERY_REWRITING else [question]
        print("Queries:", *queries, sep="\n  ")
        for hit in search(question, document, conn, queries=queries):
            print(f"p.{hit['page']} [{hit['type']}] {hit['section']} | {hit['text'][:110]!r}")
