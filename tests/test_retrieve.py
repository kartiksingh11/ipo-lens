import pytest

import retrieve
from db import get_db, insert_chunks
from llm import Reply
from store import keyword_query, keyword_search


@pytest.fixture
def conn(tmp_path):
    conn = get_db(tmp_path / "test.db")
    insert_chunks(conn, [("a.pdf", 1, "RISK FACTORS", "text", i, f"part {i}", f"part {i}") for i in range(4)])
    insert_chunks(conn, [
        ("a.pdf", 1, "RISK FACTORS", "table", 0, "summary", "| full table |"),
        ("b.pdf", 1, "RISK FACTORS", "text", 0, "part of another document", "part of another document"),
    ])
    conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('rebuild')")
    yield conn
    conn.close()


def test_fusion_prefers_items_in_both_lists():
    assert retrieve.fuse([[1, 2, 3], [4, 2, 5]])[0] == 2


def test_keyword_query_maps_synonyms_and_quotes_terms():
    assert keyword_query('objects of the "issue"') == '"issue" OR "objects" OR "offer"'


def test_keyword_search_stays_in_one_document(conn):
    ids = keyword_search("part", conn, "b.pdf", 10)
    assert [c["doc"] for c in retrieve.load_chunks(ids, conn)] == ["b.pdf"]


def test_expand_adds_neighbours_and_full_table(conn):
    chunks = retrieve.load_chunks([2, 5], conn)
    passages = retrieve.expand(chunks, conn)
    assert len(passages) == 1
    assert passages[0]["text"] == "part 0\npart 1\npart 2\n| full table |"
    assert passages[0]["types"] == ["table", "text"]


def test_rewrite_falls_back_to_the_question(monkeypatch):
    monkeypatch.setattr(retrieve, "chat", lambda *a, **k: Reply("not json", 5))
    assert retrieve.rewrite_query("Who are the promoters?") == (["Who are the promoters?"], 0)


def test_best_rank():
    assert retrieve.best_rank(7, [[1, 7], [7]]) == 1
    assert retrieve.best_rank(9, [[1, 7]]) is None
