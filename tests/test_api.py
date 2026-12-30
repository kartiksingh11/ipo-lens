from fastapi.testclient import TestClient

import api

client = TestClient(api.app)
RESULT = {
    "answer": "KFin (page 3)", "not_found": False, "cited_pages": [3], "invalid_citations": [],
    "unsupported_numbers": [], "unsupported_claims": [], "tokens": 100, "seconds": {"answer": 1.0},
    "sources": [{"page": 3, "section": "COVER", "types": ["text"], "text": "long text"}],
}


def test_ask_returns_answer_with_sources(monkeypatch):
    monkeypatch.setattr(api, "list_docs", lambda: {"a.pdf": 10})
    monkeypatch.setattr(api, "answer", lambda question, doc: RESULT)
    r = client.post("/ask", json={"question": "Who is the registrar?", "doc": "a.pdf"})
    assert r.status_code == 200
    assert r.json()["sources"] == [{"page": 3, "section": "COVER", "types": ["text"]}]


def test_unknown_document_is_404(monkeypatch):
    monkeypatch.setattr(api, "list_docs", lambda: {})
    assert client.post("/ask", json={"question": "Who is it?", "doc": "x.pdf"}).status_code == 404


def test_empty_question_is_rejected():
    assert client.post("/ask", json={"question": "", "doc": "a.pdf"}).status_code == 422
