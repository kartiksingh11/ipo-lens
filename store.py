"""Embed chunks with Ollama (nomic-embed-text), store vectors in SQLite, and run hybrid search:
dense (numpy cosine) + keyword (SQLite FTS5 BM25), merged with Reciprocal Rank Fusion.

Usage:
    python store.py                                       # embed missing chunks + rebuild keyword index
    python store.py "What are the objects of the issue?"  # ...then search
"""

import re
import sqlite3
import sys
import time

import numpy as np
import ollama

from ingest import get_db

EMBED_MODEL = "nomic-embed-text"
BATCH_SIZE = 64
# nomic-embed-text was trained with task prefixes; leaving them out measurably hurts retrieval.
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "
CANDIDATES = 50  # how many results each retriever passes to the fusion step
RRF_K = 60       # standard RRF constant: dampens the advantage of rank 1 over rank 2

STOPWORDS = set("""a an and any are as at be by can do does for from has have how in is it its
    me of on or our than that the their there these this to was what when where which who why will
    with tell give list about company""".split())
# DRHPs say "Offer"; investors usually say "issue" or "IPO".
SYNONYMS = {"issue": "offer", "ipo": "offer", "promoters": "promoter"}


# ---------- indexing ----------

def ensure_schema(conn: sqlite3.Connection) -> None:
    cols = {row[1] for row in conn.execute("PRAGMA table_info(chunks)")}
    if "embedding" not in cols:
        conn.execute("ALTER TABLE chunks ADD COLUMN embedding BLOB")
    # External-content FTS5 table: the index points at chunks.text instead of storing a copy.
    conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts "
                 "USING fts5(text, content='chunks', content_rowid='id')")


def embed(texts: list[str]) -> np.ndarray:
    """Return L2-normalised float32 vectors, so cosine similarity becomes a dot product."""
    vecs = np.array(ollama.embed(model=EMBED_MODEL, input=texts)["embeddings"], dtype=np.float32)
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def index(conn: sqlite3.Connection, progress=None) -> int:
    """Embed chunks that have no vector (resumable, commits per batch), then rebuild the
    keyword index. `progress(done, total)` is an optional callback for UIs."""
    ensure_schema(conn)
    todo = conn.execute("SELECT id, text FROM chunks WHERE embedding IS NULL ORDER BY id").fetchall()
    for i in range(0, len(todo), BATCH_SIZE):
        batch = todo[i : i + BATCH_SIZE]
        vecs = embed([DOC_PREFIX + text for _, text in batch])
        with conn:
            conn.executemany("UPDATE chunks SET embedding = ? WHERE id = ?",
                             [(v.tobytes(), cid) for (cid, _), v in zip(batch, vecs)])
        if progress:
            progress(i + len(batch), len(todo))
    with conn:  # chunk ids change on re-ingest, so rebuild the whole index (takes < 1 s)
        conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('rebuild')")
    return len(todo)


# ---------- retrieval ----------

_cache: dict = {}  # loaded matrix, so repeated searches don't re-read SQLite


def load_matrix(conn: sqlite3.Connection):
    count = conn.execute("SELECT COUNT(*), MAX(id) FROM chunks WHERE embedding IS NOT NULL").fetchone()
    if _cache.get("count") != count:
        rows = conn.execute("SELECT id, doc, page, text, embedding FROM chunks "
                            "WHERE embedding IS NOT NULL ORDER BY id").fetchall()
        _cache.update(
            count=count,
            meta={r[0]: {"id": r[0], "doc": r[1], "page": r[2], "text": r[3]} for r in rows},
            ids=np.array([r[0] for r in rows]),
            docs=np.array([r[1] for r in rows]),
            matrix=np.vstack([np.frombuffer(r[4], dtype=np.float32) for r in rows]),
        )
    return _cache


def dense_search(query: str, conn, doc: str | None, n: int) -> list[int]:
    c = load_matrix(conn)
    scores = c["matrix"] @ embed([QUERY_PREFIX + query])[0]  # unit vectors: dot = cosine
    if doc:
        scores = np.where(c["docs"] == doc, scores, -np.inf)
    return [int(c["ids"][i]) for i in np.argsort(-scores)[:n] if np.isfinite(scores[i])]


def keyword_query(query: str) -> str:
    words = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if w not in STOPWORDS and len(w) > 1]
    terms = set(words) | {SYNONYMS[w] for w in words if w in SYNONYMS}
    return " OR ".join(f'"{t}"' for t in sorted(terms))  # quoted: user text can't break FTS syntax


def keyword_search(query: str, conn, doc: str | None, n: int) -> list[int]:
    fts = keyword_query(query)
    if not fts:
        return []
    rows = conn.execute(
        "SELECT c.id FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid "
        "WHERE chunks_fts MATCH ? AND (? IS NULL OR c.doc = ?) "
        "ORDER BY bm25(chunks_fts) LIMIT ?", (fts, doc, doc, n)).fetchall()
    return [r[0] for r in rows]


def search(query: str, k: int = 5, conn: sqlite3.Connection | None = None,
           doc: str | None = None) -> list[dict]:
    """Hybrid search: Reciprocal Rank Fusion of dense and BM25 rankings."""
    conn = conn or get_db()
    ensure_schema(conn)
    dense = dense_search(query, conn, doc, CANDIDATES)
    keyword = keyword_search(query, conn, doc, CANDIDATES)
    fused: dict[int, float] = {}
    for ranking in (dense, keyword):
        for rank, cid in enumerate(ranking):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)
    top = sorted(fused, key=fused.get, reverse=True)[:k]
    meta = load_matrix(conn)["meta"]
    return [{**meta[cid], "score": fused[cid],
             "dense_rank": dense.index(cid) + 1 if cid in dense else None,
             "keyword_rank": keyword.index(cid) + 1 if cid in keyword else None}
            for cid in top]


if __name__ == "__main__":
    conn = get_db()
    n = index(conn, progress=lambda d, t: print(f"\rEmbedded {d}/{t}", end="", flush=True))
    print(f"\nNewly embedded: {n} chunks; keyword index rebuilt")
    for query in sys.argv[1:]:
        t = time.time()
        hits = search(query, k=5, conn=conn)
        print(f'\nTop 5 for "{query}" ({(time.time() - t) * 1000:.0f} ms)')
        for rank, h in enumerate(hits, 1):
            print(f"#{rank} rrf={h['score']:.4f} dense#{h['dense_rank']} bm25#{h['keyword_rank']} "
                  f"p.{h['page']} | {h['text'][:110].replace(chr(10), ' ')}")
