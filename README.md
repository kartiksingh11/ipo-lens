# IPO Lens

Ask questions about an Indian IPO offer document (DRHP) and get answers **with page citations**, grounded only in the document.

> **Q:** What are the objects of the offer?
> **A:** 1. Repayment/pre-payment of certain outstanding borrowings (page 110) 2. General corporate purposes (page 110)

## Results (30 hand-labelled questions on 3 DRHPs, ~1,600 pages)

| Question type | Answers correct | Right page in top 5 |
|---|---|---|
| Number (revenue, PAT, borrowings, issue size…) | **15/15 (100%)** | 15/15 |
| Text (objects, promoters, risks, raw materials…) | **9/12 (75%)** | 10/12 |
| Not in the document (must refuse) | **3/3 (100%)** | – |
| **Total** | **27/30 (90%)** | **25/27 (93%)** |

0 hallucinated citations. The DRHPs are NLC (power), Sunil Gold (jewellery) and Maharashtra Oil (edible oil). Every question was labelled from the PDF text, not from the system's own answers. Text questions fail most, because the user's words differ from the document's ("objects of the offer" vs a table titled "Utilisation of Net Proceeds"). Details and failure analysis: [docs/decisions.md](docs/decisions.md) (Step 6, Upgrade 1).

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

Everything is stored in one SQLite file (`data/ipolens.db`). There is no vector database, because an exact numpy search over ~9.3k vectors (3 DRHPs) takes a few milliseconds. Why each choice was made, and what the alternatives were: [docs/decisions.md](docs/decisions.md).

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
python eval.py --label my-change        # score all 30 questions, per type; logged to eval/results.csv + eval/history.csv
python eval.py --label x --type text    # or only one type (--doc filters by document)
```

Indexing a 500-page DRHP takes about 11 minutes on a laptop GPU or CPU. This happens once per document.

## Limitations

- Tables are flattened to text. Complex financial tables can lose their row/column meaning.
- Citations are checked per page, not per claim.
- The Groq free tier allows about 3 questions per minute, and the app waits and retries automatically.
- When a document gives a figure on two bases (e.g. Restated vs Proforma revenue), the answer may mention only one.
- Text questions fail when the question's words differ from the document's (see Results).
- PDFs with a damaged text layer (dropped letters, broken numbers) would need OCR. One such DRHP was rejected for the eval.
- The eval uses ~100k Groq tokens per full run, about half the free tier's 200k/day, and the model's answers vary a little between runs (about ±1 question).

## Next steps (measure each with `eval.py`)

1. Query rewriting: restate the question in the DRHP's vocabulary before searching. This targets the text failures.
2. Table-aware extraction (`page.find_tables()`) for the financial statement pages.
3. Prompt rule: "if a figure is reported on more than one basis, give all of them".
4. A reranker on the top ~20 candidates, and per-claim citation checks.
