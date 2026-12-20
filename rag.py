"""Answer a question about the DRHP using only retrieved chunks, with page citations.

Usage:
    python rag.py "How will the net proceeds of the fresh issue be used?"
"""

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import ollama

from ingest import get_db
from store import search


def load_env(path: Path = Path(".env")) -> None:
    """Minimal .env reader (KEY=value lines), so we don't need python-dotenv."""
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_env()

# Answer model. With GROQ_API_KEY set we use Groq's free hosted gpt-oss-20b;
# otherwise we fall back to a small local Ollama model (8B didn't fit this laptop's 5.9 GB RAM).
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
OLLAMA_MODEL = "qwen2.5:3b"
LLM_NAME = f"groq/{GROQ_MODEL}" if GROQ_API_KEY else f"ollama/{OLLAMA_MODEL}"
TOP_K = 5  # each hit is expanded to ~3 chunks, so the LLM sees roughly 2-3k tokens
NOT_FOUND = "Not found in the document."

SYSTEM_PROMPT = f"""You are IPO Lens, an assistant that answers questions about an IPO offer document (DRHP).

Rules:
1. Answer ONLY using the CONTEXT below. Do not use outside knowledge, even if you know the company.
2. Put a citation right after each fact, in exactly this format: (page X). X must be the number from
   the "=== page X ===" header above that passage. Ignore page numbers printed inside the passage text.
3. If the CONTEXT does not contain the answer, reply exactly: "{NOT_FOUND}"
4. Copy numbers, amounts and names exactly as written. Do not calculate or estimate new figures.
5. Be concise. Use a short list when the answer has several items."""


def expand(hits: list[dict], conn) -> list[dict]:
    """Small-to-big: search on small chunks, but give the LLM each hit plus its neighbours
    (chunk before/after on the same page), merged into one passage per page."""
    passages: dict[tuple, dict] = {}
    for rank, h in enumerate(hits, 1):
        key = (h["doc"], h["page"])
        p = passages.setdefault(key, {"doc": h["doc"], "page": h["page"], "rank": rank, "ids": set()})
        p["ids"].update(r[0] for r in conn.execute(
            "SELECT id FROM chunks WHERE doc = ? AND page = ? AND id BETWEEN ? AND ?",
            (h["doc"], h["page"], h["id"] - 1, h["id"] + 1)))
    for p in passages.values():
        ids = sorted(p.pop("ids"))
        rows = conn.execute(f"SELECT text FROM chunks WHERE id IN ({','.join('?' * len(ids))}) "
                            "ORDER BY id", ids).fetchall()
        p["text"] = "\n".join(r[0] for r in rows)  # neighbours overlap by ~150 chars; harmless
    return sorted(passages.values(), key=lambda p: p["rank"])


def build_context(passages: list[dict]) -> str:
    return "\n\n".join(f"=== page {p['page']} ===\n{p['text']}" for p in passages)


def check_citations(answer: str, passages: list[dict]) -> tuple[list[int], list[int]]:
    """Return (cited pages, cited pages that were NOT in the context). Catches "(page 6)",
    "pages 6 and 261", "page 6, 12"."""
    cited = set()
    for group in re.findall(r"\bpages?\s+(\d+(?:\s*(?:,|and|&|-|–)\s*(?:pages?\s+)?\d+)*)", answer, re.I):
        cited.update(int(n) for n in re.findall(r"\d+", group))
    retrieved = {p["page"] for p in passages}
    return sorted(cited), sorted(cited - retrieved)


def call_llm(messages: list[dict]) -> str:
    """Send chat messages to Groq (if a key is set) or local Ollama. temperature=0 for both:
    deterministic output, no creative rewording of facts."""
    if GROQ_API_KEY:
        req = urllib.request.Request(
            GROQ_URL,
            data=json.dumps({"model": GROQ_MODEL, "messages": messages, "temperature": 0}).encode(),
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json",
                "User-Agent": "ipo-lens/0.1",  # Groq's CDN blocks the default Python-urllib agent
            },
        )
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    return json.load(resp)["choices"][0]["message"]["content"].strip()
            except urllib.error.HTTPError as e:
                # Free tier allows ~8k tokens/minute (~3 questions). On 429, wait as told, then retry.
                if e.code == 429 and attempt < 3:
                    time.sleep(min(float(e.headers.get("retry-after") or 5), 30))
                    continue
                raise RuntimeError(f"Groq API error {e.code}: {e.read().decode(errors='replace')}") from None

    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=messages,
        # Set num_ctx explicitly: if the prompt exceeds Ollama's window it is cut off silently.
        # 6 chunks + prompt is ~1.7k tokens; 4096 leaves room to answer and saves RAM.
        options={"temperature": 0, "num_ctx": 4096},
    )
    return response["message"]["content"].strip()


def answer(question: str, k: int = TOP_K, doc: str | None = None) -> dict:
    conn = get_db()
    passages = expand(search(question, k=k, conn=conn, doc=doc), conn)
    text = call_llm([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"CONTEXT:\n{build_context(passages)}\n\nQUESTION: {question}"},
    ])
    cited, invalid = check_citations(text, passages)
    return {
        "question": question,
        "answer": text,
        "not_found": NOT_FOUND.lower().rstrip(".") in text.lower(),
        "cited_pages": cited,
        "invalid_citations": invalid,  # cited pages not in the context = likely hallucination
        "sources": passages,  # exactly what the LLM saw, one passage per page
    }


if __name__ == "__main__":
    questions = sys.argv[1:] or ["How will the net proceeds of the fresh issue be used?"]
    print(f"Answer model: {LLM_NAME}")
    for q in questions:
        t = time.time()
        r = answer(q)
        print(f"\nQ: {q}  ({time.time() - t:.1f}s)")
        print(f"Retrieved pages: {[c['page'] for c in r['sources']]}")
        print(f"\n{r['answer']}\n")
        print(f"Cited pages: {r['cited_pages']} | not_found={r['not_found']} "
              f"| invalid citations: {r['invalid_citations'] or 'none'}")
        print("-" * 80)
