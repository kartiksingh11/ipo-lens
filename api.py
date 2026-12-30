"""REST API over the same pipeline as the UI.

Run:   uvicorn api:app
Docs:  http://localhost:8000/docs
"""

from contextlib import closing

from fastapi import FastAPI, HTTPException
from groq import APIError
from pydantic import BaseModel, Field

from db import get_db
from rag import answer
from store import indexed_docs

app = FastAPI(title="IPO Lens")


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    doc: str


class Source(BaseModel):
    page: int
    section: str
    types: list[str]


class Answer(BaseModel):
    answer: str
    not_found: bool
    cited_pages: list[int]
    invalid_citations: list[int]
    unsupported_numbers: list[str]
    unsupported_claims: list[str] | None  # null = the check could not run
    sources: list[Source]
    tokens: int
    seconds: dict[str, float]


def list_docs() -> dict[str, int]:
    with closing(get_db()) as conn:
        return indexed_docs(conn)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/documents")
def documents() -> dict[str, int]:
    """Indexed documents and their page counts."""
    return list_docs()


@app.post("/ask")
def ask(body: Question) -> Answer:
    if body.doc not in list_docs():
        raise HTTPException(404, f"Document not indexed: {body.doc}")
    try:
        return Answer(**answer(body.question, body.doc))
    except (APIError, ConnectionError) as e:
        raise HTTPException(503, "The language model is unavailable. Try again shortly.") from e
