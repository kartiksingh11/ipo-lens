"""SQLite schema and connection."""

import sqlite3
from pathlib import Path

from config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS pages (
    doc          TEXT    NOT NULL,
    page         INTEGER NOT NULL,  -- 1-based, matches the PDF viewer
    section      TEXT    NOT NULL,  -- e.g. RISK FACTORS
    text         TEXT    NOT NULL,
    image_status TEXT    NOT NULL,  -- none | pending | done
    PRIMARY KEY (doc, page)
);
CREATE TABLE IF NOT EXISTS chunks (
    id        INTEGER PRIMARY KEY,
    doc       TEXT    NOT NULL,
    page      INTEGER NOT NULL,
    section   TEXT    NOT NULL,
    type      TEXT    NOT NULL,     -- text | table | image
    chunk_idx INTEGER NOT NULL,     -- position within its page and type
    text      TEXT    NOT NULL,     -- what search looks at
    content   TEXT    NOT NULL,     -- what the LLM reads
    embedding BLOB,                 -- unit-length float32 vector
    UNIQUE (doc, page, type, chunk_idx)
);
-- Small indexes for two checks that run on every page load and would otherwise read the whole table.
CREATE INDEX IF NOT EXISTS chunks_to_embed ON chunks (doc) WHERE embedding IS NULL;
CREATE INDEX IF NOT EXISTS chunks_embedded ON chunks (id) WHERE embedding IS NOT NULL;
CREATE TABLE IF NOT EXISTS analyses (
    doc     TEXT PRIMARY KEY,
    created TEXT NOT NULL,
    result  TEXT NOT NULL           -- Analysis as JSON
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts
    USING fts5(text, section, content='chunks', content_rowid='id');
"""


def get_db(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Open the database, creating the tables if needed."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=60)
    conn.executescript(SCHEMA)
    return conn


def insert_chunks(conn: sqlite3.Connection, rows: list[tuple]) -> None:
    """Insert (doc, page, section, type, chunk_idx, text, content) rows."""
    conn.executemany(
        "INSERT INTO chunks (doc, page, section, type, chunk_idx, text, content) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
