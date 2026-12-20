"""Ingest: read a DRHP PDF page by page, save the pages, then split them into chunks.

Usage:
    python ingest.py nlc_dhrp.pdf
"""

import sqlite3
import sys
from pathlib import Path

import fitz  # PyMuPDF

DB_PATH = Path("data/ipolens.db")
CHUNK_SIZE = 800     # target characters per chunk (~200 tokens)
CHUNK_OVERLAP = 150  # characters repeated between neighbouring chunks
MIN_CHUNK = 50       # drop fragments shorter than this (lone page numbers, headers)


def get_db(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """CREATE TABLE IF NOT EXISTS pages (
               doc  TEXT    NOT NULL,
               page INTEGER NOT NULL,   -- 1-based, matches the PDF viewer
               text TEXT    NOT NULL,
               PRIMARY KEY (doc, page)
           );
           CREATE TABLE IF NOT EXISTS chunks (
               id        INTEGER PRIMARY KEY,
               doc       TEXT    NOT NULL,
               page      INTEGER NOT NULL,
               chunk_idx INTEGER NOT NULL,  -- position of the chunk within its page
               text      TEXT    NOT NULL,
               UNIQUE (doc, page, chunk_idx)
           );"""
    )
    return conn


def extract_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """Return [(page_number, text), ...] with 1-based page numbers."""
    with fitz.open(pdf_path) as pdf:
        # Plain get_text keeps the PDF's own reading order. sort=True was ~7x slower
        # (58s vs 8s on a 521-page DRHP) and gave no better order on this document.
        return [(i + 1, page.get_text("text")) for i, page in enumerate(pdf)]


def clean(text: str) -> str:
    """Collapse runs of spaces in each line and drop blank lines."""
    lines = (" ".join(line.split()) for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into chunks of about `size` characters, with `overlap` characters shared
    between neighbours. Cut at a natural break (line, sentence, space) instead of mid-word."""
    chunks, start = [], 0
    while start < len(text):
        end = start + size
        if end < len(text):
            # Look for the best break point in the last 40% of the window.
            window = text[start + int(size * 0.6) : end]
            for sep in ("\n", ". ", " "):
                cut = window.rfind(sep)
                if cut != -1:
                    end = start + int(size * 0.6) + cut + len(sep)
                    break
        chunk = text[start:end].strip()
        if len(chunk) >= MIN_CHUNK:
            chunks.append(chunk)
        if end >= len(text):
            break
        # Step back by `overlap`, then forward to the next space so we don't start mid-word.
        next_start = end - overlap
        space = text.find(" ", next_start, end)
        start = max(space + 1 if space != -1 else next_start, start + 1)
    return chunks


def ingest(pdf_path: Path, conn: sqlite3.Connection) -> tuple[int, int]:
    doc = pdf_path.name
    pages = extract_pages(pdf_path)
    chunk_rows = [
        (doc, num, idx, chunk)
        for num, text in pages
        for idx, chunk in enumerate(split_text(clean(text)))
    ]
    with conn:  # one transaction; re-running replaces the old rows (idempotent)
        conn.execute("DELETE FROM pages WHERE doc = ?", (doc,))
        conn.execute("DELETE FROM chunks WHERE doc = ?", (doc,))
        conn.executemany(
            "INSERT INTO pages (doc, page, text) VALUES (?, ?, ?)",
            [(doc, num, text) for num, text in pages],
        )
        conn.executemany(
            "INSERT INTO chunks (doc, page, chunk_idx, text) VALUES (?, ?, ?, ?)", chunk_rows
        )
    return len(pages), len(chunk_rows)


if __name__ == "__main__":
    pdf = Path(sys.argv[1] if len(sys.argv) > 1 else "nlc_dhrp.pdf")
    conn = get_db()
    n_pages, n_chunks = ingest(pdf, conn)

    empty = conn.execute(
        "SELECT COUNT(*) FROM pages WHERE doc = ? AND LENGTH(TRIM(text)) < 20", (pdf.name,)
    ).fetchone()[0]
    print(f"Ingested {pdf.name}: {n_pages} pages ({empty} near-empty, possibly scanned)")

    avg, lo, hi = conn.execute(
        "SELECT AVG(LENGTH(text)), MIN(LENGTH(text)), MAX(LENGTH(text)) FROM chunks WHERE doc = ?",
        (pdf.name,),
    ).fetchone()
    print(f"Chunks: {n_chunks} ({n_chunks / n_pages:.1f} per page), "
          f"length avg {avg:.0f} / min {lo} / max {hi} chars")

    sample_page = min(10, n_pages)
    rows = conn.execute(
        "SELECT chunk_idx, text FROM chunks WHERE doc = ? AND page = ? ORDER BY chunk_idx LIMIT 2",
        (pdf.name, sample_page),
    ).fetchall()
    for idx, text in rows:
        print(f"\n--- page {sample_page}, chunk {idx} ({len(text)} chars) ---\n{text}")
