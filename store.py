"""Index chunks for search: embeddings (Ollama) and a keyword index (SQLite FTS5).

Usage:
    python store.py    # embed new chunks and rebuild the keyword index
"""

import re
import sqlite3
from contextlib import closing

import numpy as np
import ollama

from config import EMBED_MODEL
from db import get_db

BATCH_SIZE = 64
# Task prefixes that nomic-embed-text expects.
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "

STOPWORDS = set("""a an and any are as at be by can do does for from has have how in is it its
    me of on or our than that the their there these this to was what when where which who why will
    with tell give list about company""".split())
# Investor wording -> DRHP wording.
SYNONYMS = {"issue": "offer", "ipo": "offer", "promoters": "promoter"}


# ---------- indexing ----------

def embed(texts: list[str]) -> np.ndarray:
    """Return unit-length float32 vectors, so a dot product gives cosine similarity."""
    vecs = np.array(ollama.embed(model=EMBED_MODEL, input=texts, keep_alive="30m")["embeddings"], dtype=np.float32)
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def index(conn: sqlite3.Connection, progress=None) -> int:
    """Embed chunks that have no vector yet, then rebuild the keyword index.
    Saves after every batch, so an interrupted run can be continued."""
    todo = conn.execute("SELECT id, text FROM chunks WHERE embedding IS NULL ORDER BY id").fetchall()
    for i in range(0, len(todo), BATCH_SIZE):
        batch = todo[i : i + BATCH_SIZE]
        vecs = embed([DOC_PREFIX + text for _, text in batch])
        with conn:
            conn.executemany("UPDATE chunks SET embedding = ? WHERE id = ?",
                             [(v.tobytes(), cid) for (cid, _), v in zip(batch, vecs)])
        if progress:
            progress(i + len(batch), len(todo))
    with conn:
        conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('rebuild')")
    return len(todo)


def indexed_docs(conn: sqlite3.Connection) -> dict[str, int]:
    """Fully embedded documents and their page counts."""
    return dict(conn.execute(
        "SELECT doc, COUNT(*) FROM pages "
        "WHERE doc NOT IN (SELECT doc FROM chunks WHERE embedding IS NULL) GROUP BY doc"))


# ---------- searching ----------

_cache: dict = {}  # vectors kept in memory between searches


def load_vectors(conn: sqlite3.Connection) -> dict:
    """Load all vectors into one matrix, reloading only when the chunks change."""
    version = conn.execute(
        "SELECT COUNT(*), MAX(id) FROM chunks WHERE embedding IS NOT NULL").fetchone()
    if _cache.get("version") != version:
        rows = conn.execute(
            "SELECT id, doc, section, embedding FROM chunks WHERE embedding IS NOT NULL").fetchall()
        _cache.update(
            version=version,
            ids=np.array([r[0] for r in rows]),
            docs=np.array([r[1] for r in rows]),
            sections=np.array([r[2] for r in rows]),
            matrix=np.vstack([np.frombuffer(r[3], dtype=np.float32) for r in rows]),
        )
    return _cache


def dense_search(query: str, conn: sqlite3.Connection, doc: str, n: int,
                 sections: tuple[str, ...] = ()) -> list[int]:
    """Return the ids of the n chunks closest in meaning to the query, optionally within sections."""
    vectors = load_vectors(conn)
    allowed = vectors["docs"] == doc
    if sections:
        allowed &= np.isin(vectors["sections"], sections)
    scores = vectors["matrix"][allowed] @ embed([QUERY_PREFIX + query])[0]
    return vectors["ids"][allowed][np.argsort(-scores)[:n]].tolist()


def keyword_query(query: str) -> str:
    """Turn a question into an FTS5 query: quoted keywords joined with OR."""
    words = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if w not in STOPWORDS and len(w) > 1]
    terms = set(words) | {SYNONYMS[w] for w in words if w in SYNONYMS}
    return " OR ".join(f'"{t}"' for t in sorted(terms))


def keyword_search(query: str, conn: sqlite3.Connection, doc: str, n: int,
                   sections: tuple[str, ...] = ()) -> list[int]:
    """Return the ids of the n best BM25 keyword matches, optionally within sections."""
    fts_query = keyword_query(query)
    if not fts_query:
        return []
    in_sections = f"AND c.section IN ({','.join('?' * len(sections))}) " if sections else ""
    return [r[0] for r in conn.execute(
        "SELECT c.id FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid "
        f"WHERE chunks_fts MATCH ? AND c.doc = ? {in_sections}ORDER BY bm25(chunks_fts) LIMIT ?",
        (fts_query, doc, *sections, n))]


if __name__ == "__main__":
    with closing(get_db()) as conn:
        n = index(conn, lambda d, t: print(f"Embedded {d}/{t}", flush=True))
        print(f"{n} new chunks embedded, keyword index rebuilt")
