# IPO Lens

Ask questions about an Indian IPO offer document (DRHP) and get answers **with page citations**, grounded only in the document.

> **Q:** What are the objects of the offer?
> **A:** 1. Repayment/pre-payment of certain outstanding borrowings (page 110) 2. General corporate purposes (page 110)

## Results

46 labelled questions on 3 DRHPs (1,609 pages: power, jewellery, edible oil).

| Question type | v1 (text only) | v2 (text + tables + charts) |
|---|---|---|
| Text | 9/12 | 10/12 |
| Number | 15/15 | 14/15 |
| Not in the document (must refuse) | 3/3 | 3/3 |
| Table | 8/10 | **10/10** |
| Chart or diagram | not measured | **6/6** |
| **Total** | 35/40 | **43/46 (93%)** |

The right page was retrieved for **42 of 43** answerable questions (98%), and no answer cited a page that was not retrieved.
The logged run shows 42/46; one more answer was correct but used a spelling ("soya bean") the labels did not accept.

**Optional search steps** (37 text, number and table questions). Neither found more pages, so both are off by default:

| Search | Right page found | MRR | Extra time per search |
|---|---|---|---|
| **Hybrid (default)** | **36/37** | 0.86 | - |
| + query rewriting | 36/37 | 0.82 | one LLM call |
| + MiniLM reranker | 35/37 | 0.81 | 5 s |
| + MiniLM reranker, fused with hybrid rank | 36/37 | 0.90 | 5 s |

Failure analysis and the reasons behind each choice: [docs/decisions.md](docs/decisions.md).

## How it works

```
PDF ─► ingest.py   classify each page, then:
        ├─ extract_text()     text chunks with page and section
        ├─ extract_tables()   clean markdown tables + a short search summary
        └─ describe_image()   vision model describes charts and scanned pages
                 │
       store.py  ▼  one SQLite file: chunks, nomic-embed-text vectors, FTS5 keyword index
                 │
question ─► retrieve.py   rewrite query ─► dense + BM25 ─► Reciprocal Rank Fusion ─► rerank ─► top 5 + context
                 │
          rag.py ▼  grounded prompt ─► answer with (page X) citations, or "Not found"
                 │
        checks.py▼  cited pages retrieved?  figures in the source?  claims supported?
                 │
       app.py (Streamlit UI)  ·  api.py (FastAPI)
```

| File | Job |
|---|---|
| `config.py` | All settings |
| `db.py` | SQLite schema |
| `ingest.py` | PDF → text, table and image chunks |
| `store.py` | Embeddings, keyword index, dense and keyword search |
| `retrieve.py` | Query rewriting, rank fusion, reranking, context building |
| `llm.py` | Every model call (Groq, or local Ollama as fallback) |
| `rag.py` | Answer pipeline and request log |
| `checks.py` | Citation, figure and claim checks |
| `analysis.py` | IPO overview, financial trends and red flags, each checked against its page |
| `report.py` | PDF report |
| `app.py`, `api.py` | Streamlit UI and REST API |
| `eval.py` | Scores search and answers against `eval/questions.csv` |

## Setup

1. Python 3.10+ and [Ollama](https://ollama.com), then:
   ```
   pip install -r requirements.txt
   ollama pull nomic-embed-text
   ```
2. Copy `.env.example` to `.env` and add a free [Groq API key](https://console.groq.com/keys).
   Without a key, answers come from local Ollama `qwen2.5:3b` and images are skipped.

## Run

```
python ingest.py nlc_dhrp.pdf                      # text and tables
python ingest.py nlc_dhrp.pdf --images             # charts (resumable, uses the Groq vision model)
python store.py                                    # embed and index

python rag.py nlc_dhrp.pdf "Who are the promoters?"
python analysis.py nlc_dhrp.pdf                    # cited analysis + PDF in data/reports/ (a few minutes)
python -m streamlit run app.py                     # UI
python -m uvicorn api:app                          # API, docs at http://localhost:8000/docs
docker compose up --build                          # API and UI in Docker (Ollama stays on the host)

python -m pytest                                   # needs requirements-dev.txt
python eval.py --label my-change                   # score answers
python eval.py --label x --retrieval-only          # score search only
```

## IPO analysis

`analysis.py` turns a DRHP into a cited research summary: business, IPO structure, promoters, risks, valuation data,
financial trends, points to investigate and open questions.

- Each step searches only the relevant DRHP sections, and its JSON output is validated with Pydantic.
- Growth, margins and figure-based flags are calculated in Python, not by the LLM.
- A statement is dropped if no retrieved page holds its figures. A wrong page number is corrected.
- Strengths and concerns are picked from the checked statements, not rewritten.
- There is no overall score and no advice to subscribe.

Each question is logged to `data/logs/requests.jsonl` with its timings, token use and check results.

## Limitations

- **Known failures:** the NLC registrar (the right page is read, but the model says "Not found"), the Maharashtra Oil
  promoters (confused with the promoter group), and one percentage of expenses (it quotes the percentage of revenue).
- **Charts:** the vision model can put a value under the wrong year. The UI asks users to verify chart-based answers.
- **IPO analysis:** not evaluated yet. The current version passes its unit tests but has not completed a real run; the
  first version was checked by hand on one DRHP and then corrected (see docs/decisions.md). One run uses about 28,000 tokens.
- **Checks:** figures are checked for presence in the source, not for the right row or meaning. The claim check has not
  caught a real error so far; it passed one wrong answer.
- **Groq free tier:** 100 requests a day each for the claim check and vision models, and 8,000 tokens a minute.
  When the limit is hit, the claim check is skipped and the UI says so.
- **Evaluation size:** 46 questions, so one question moves the total by about 2 points. Six chart questions is a small sample.
- PDFs with a damaged text layer would need OCR.
