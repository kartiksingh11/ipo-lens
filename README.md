# IPO Lens

Ask questions about an Indian IPO offer document (DRHP) and get answers **with page citations**, grounded only in the document.

> **Q:** What are the objects of the offer?
> **A:** 1. Repayment/pre-payment of certain outstanding borrowings (page 110) 2. General corporate purposes (page 110)

## Results (10 hand-labelled questions on a 521-page DRHP)

| Retrieval: right page in top 5 | Answers correct | Hallucinated citations | Avg latency |
|---|---|---|---|
| **9/9 (100%)** | **9/10 (90%)** | **0** | ~2 s (12 s including free-tier rate-limit waits) |

Questions include amounts, names, lists, financials, and one whose answer is not in a DRHP (grey market premium), which the system correctly refuses to answer. Details: [docs/decisions.md](docs/decisions.md#step-6-evaluation-evalpy-evalquestionscsv).

## How it works

```
PDF ─► ingest.py ─► pages ─► ~800-char chunks (150 overlap, never cross a page)
                                        │
                     store.py ◄─────────┘  nomic-embed-text vectors (local Ollama) + SQLite FTS5 keyword index
                        │
question ─► hybrid search: dense cosine (numpy) + BM25 ─► Reciprocal Rank Fusion ─► top 5
                        │
                     rag.py: expand each hit with neighbouring chunks ─► strict prompt
                        │    ("answer ONLY from context, cite (page X), else 'Not found'")
                        ▼
                     LLM (Groq gpt-oss-20b, temp 0) ─► code checks cited pages were actually retrieved
                        │
                     app.py: Streamlit chat, cited pages, source passages shown
```

| File | Job |
|---|---|
| `ingest.py` | PDF → page text → chunks, in SQLite |
| `store.py` | Embeddings, keyword index, hybrid search |
| `rag.py` | Expansion, prompt, LLM call, citation check |
| `app.py` | Streamlit UI (upload, index, chat) |
| `eval.py` | Scores retrieval and answers against `eval/questions.csv` |

Everything is stored in one SQLite file (`data/ipolens.db`). There is no vector database, because an exact numpy search over ~3.4k vectors takes under 5 ms. Why each choice was made, and what the alternatives were: [docs/decisions.md](docs/decisions.md).

## Setup (Windows)

1. Python 3.10+ and [Ollama](https://ollama.com), then:
   ```
   pip install -r requirements.txt
   ollama pull nomic-embed-text
   ```
2. Copy `.env.example` to `.env` and add a free [Groq API key](https://console.groq.com/keys).
   Without a key, the app falls back to local Ollama `qwen2.5:3b` (needs about 8 GB+ of RAM).

## Run

```
python -m streamlit run app.py          # UI: upload a DRHP, then ask questions
python ingest.py nlc_dhrp.pdf           # or the command line: extract and chunk
python store.py "objects of the issue"  # embed and index, then test a search
python rag.py "Who are the promoters?"  # answer with citations
python eval.py --label my-change        # score against eval/questions.csv, logged to eval/history.csv
```

Indexing a 500-page DRHP takes about 11 minutes on a laptop GPU or CPU. This happens once per document.

## Limitations

- Tables are flattened to text. Complex financial tables can lose their row/column meaning.
- Citations are checked per page, not per claim.
- The Groq free tier allows about 3 questions per minute, and the app waits and retries automatically.
- When a document gives a figure on two bases (e.g. Restated vs Proforma revenue), the answer may mention only one.
- The eval has 10 questions: a smoke test, accurate to about ±1 because of run-to-run variation in the model's answers.

## Next steps (measure each with `eval.py`)

1. Grow the eval to 50+ questions, run each 3 times and report the mean.
2. Table-aware extraction (`page.find_tables()`) for the financial statement pages.
3. Prompt rule: "if a figure is reported on more than one basis, give all of them".
4. A reranker on the top ~20 candidates, and per-claim citation checks.
