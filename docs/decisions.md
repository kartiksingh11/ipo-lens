# IPO Lens — Design Decisions

## Step 1: Ingest (`ingest.py`)

**What we built:** PyMuPDF reads the DRHP one page at a time. Each page's text goes into SQLite as `pages(doc, page, text)`, with `(doc, page)` as the primary key. Page numbers start at 1, the same as in a PDF viewer.

**Result on `nlc_dhrp.pdf`:** 521 pages and about 2.2M characters. No page came out empty, so the PDF has a real text layer and no OCR is needed. Ingest takes about 18s.

| Decision | Why | Alternative |
|---|---|---|
| **PyMuPDF** for extraction | Fast (C library), one dependency, gives text page by page | `pypdf` (slower, worse layout), `pdfplumber` (better for tables, much slower), `unstructured` / LlamaParse (heavy or paid) |
| **Store page by page** | Citations need the page number, and the page is the smallest unit a user can check. Chunks made later will inherit the page number. | Store the whole document as one string: the page boundaries, and with them the citations, are lost |
| **SQLite** | Built in, one file, nothing to run, can be inspected with any SQL tool | Postgres (needs a server), JSON files (no queries), a vector DB (not needed yet) |
| **Primary key `(doc, page)` + delete before insert** | Re-running ingest is idempotent and never duplicates rows | Append only: duplicate rows on every re-run |
| **Plain `get_text("text")`, not `sort=True`** | Measured: `sort=True` took 58s against 8s, and the reading order was no better on this DRHP | `sort=True`, or `"blocks"` / `"dict"` mode for layout-aware parsing |
| **Detect near-empty pages** | A cheap check for scanned pages that would need OCR | Run OCR on every page (slow, and not needed here) |

**Known issue: PDF page vs. printed page.** PDF page 10 has the printed number **6**, because the cover and contents pages are not numbered. We cite the **PDF page** because it is exact and a viewer jumps straight to it. Printed page labels could be added later.

**Known limitation:** tables are flattened to plain text, with each cell on its own line. This is acceptable for an MVP. A better fix is table-aware extraction (`page.find_tables()`) for the financial pages.

**Interview version:**
> "I first ingest page by page and save the page number with the text. Every later step, chunking and retrieval, keeps that number, so citations are backed by the data and the model can't invent them. I used PyMuPDF because it's fast and has one dependency, and SQLite because it's built in. I profiled the extraction and dropped a sort option that made it 7x slower and didn't help."

---

## Step 2: Chunking (in `ingest.py`)

**What we built:** each page is cleaned (extra spaces and blank lines removed) and split into chunks of about 800 characters, with 150 characters of overlap. A chunk ends at the last line break, sentence end or space, never in the middle of a word. Chunks go into `chunks(id, doc, page, chunk_idx, text)`, and chunks under 50 characters (a lone page number, for example) are dropped.

**Result on `nlc_dhrp.pdf`:** 3,353 chunks, 6.4 per page, 712 characters on average (54 min, 799 max).

### Why chunk at all?
Embeddings and retrieval work best on short passages about one topic. A whole page (about 4,250 characters here) mixes several topics, so its embedding becomes an average of all of them and matches no question well. Small chunks also keep the LLM prompt short: 5 chunks × 800 characters is about 1k tokens, which suits an 8B model running locally.

### Chunk size trade-off (800 characters, about 200 tokens)
| Smaller (~300 chars) | Larger (~2,000 chars) |
|---|---|
| ✅ Precise embeddings: one fact per chunk | ✅ More context per hit, fewer chunks to search |
| ❌ Facts get cut from their context (a number without its label) | ❌ The embedding gets blurred by several topics, so retrieval is less precise |
| ❌ More chunks to embed and store | ❌ Fills the context window and slows a local 8B model |

800 characters is about one paragraph or one row of a definitions table. That's enough for a fact and its label to stay together, while each chunk still covers one topic. It is a starting point to tune against evaluation questions, not a fixed truth.

### Overlap trade-off (150 characters, ~19%)
- **Why overlap:** a sentence that crosses a chunk boundary would be split in two, so neither half could be found on its own. With overlap, the boundary text appears whole in at least one chunk.
- **Cost:** about 19% more chunks to embed, and near-duplicate results can appear in retrieval. 10–20% overlap is the usual range.
- **Alternative:** no overlap (cheaper, but facts at the boundaries are lost), or sentence-window retrieval.

### Other decisions
| Decision | Why | Alternative |
|---|---|---|
| **Chunks never cross a page** | Each chunk has exactly one page, so citations are always exact | Chunk across pages: a chunk would span pages 41–42, and it would be unclear which page to cite |
| **Split by characters, cut at line, sentence or space** | No tokenizer needed, fast, and good enough for English legal text | Split by tokens (needs a tokenizer); semantic chunking (embeds every sentence: slow); split by DRHP section headings (better, but more code) |
| **Drop chunks < 50 characters** | Lone page numbers and headers add noise to retrieval | Keep everything |
| **`chunk_idx` stored** | Neighbouring chunks can be fetched later to add context | Rebuild the order from `id` |

**Known limitation:** a sentence that runs across a page break is split, and overlap doesn't fix that because chunks stop at the page boundary. That's the cost of exact citations, and an acceptable one.

**Interview version:**
> "I split each page into ~800-character chunks with 150 characters of overlap, cut at line or sentence breaks. Chunks never cross a page, so every chunk has exactly one page number to cite. The size balances precision and context: small chunks embed precisely but lose surrounding context, large ones blur the embedding and use up the 8B model's context. The overlap protects facts that land on a boundary. I treat 800/150 as numbers to tune with an evaluation set, not fixed values."

---

## Step 3: Embeddings and search (`store.py`)

**What we built:** each chunk is embedded with `nomic-embed-text` (768 dimensions) through Ollama, in batches of 64. The vector is normalized to unit length and stored as a `float32` blob in a new `chunks.embedding` column. `search(query, k)` loads every vector into one numpy matrix, embeds the query, and ranks the chunks by `matrix @ q`.

**Result:** 3,353 chunks were embedded in about 11 minutes on the CPU (about 5 chunks per second; this is done once per document). Storage is 3,353 × 768 × 4 bytes ≈ **10 MB**. A search takes about 200–600 ms, almost all of it in Ollama embedding the query. The numpy step itself takes under 5 ms.

| Decision | Why | Alternative |
|---|---|---|
| **nomic-embed-text** | Free, local, 768 dimensions, 8k context, and strong on retrieval benchmarks for its size | OpenAI `text-embedding-3` (paid, cloud), `bge`/`e5` through sentence-transformers (adds PyTorch, a ~2 GB dependency), `mxbai-embed-large` (bigger and slower) |
| **`search_document:` / `search_query:` prefixes** | nomic was trained with these task prefixes, and results are worse without them. This is easy to miss. | No prefixes: works, but quietly lowers retrieval quality |
| **Normalize once when storing** | Cosine similarity becomes one matrix-vector dot product, with no division at query time | Compute the full cosine formula on every query |
| **`float32` blobs in SQLite** | Half the size of float64, the numpy default, with no loss in retrieval quality. Stored in the same table as the text. | JSON text (about 3x larger, slow to parse), a separate `.npy` file (two sources of truth to keep in sync) |
| **Embedding column on `chunks`** | Re-ingesting deletes the chunks, and their vectors go with them, so a stale vector can't be left behind | A separate `embeddings` table (risk of orphaned rows) |
| **Only embed where `embedding IS NULL`, commit per batch** | Resumable: an 11-minute job can be interrupted without starting over | Embed everything in one transaction: a crash loses it all |
| **Batch of 64** | Fewer HTTP round-trips to Ollama | One request per chunk (slower), or very large batches (memory spikes) |

### Why no vector database yet
- **The scale doesn't need one.** About 3.4k vectors (10 MB) per DRHP. A brute-force exact search over all of them is a single matrix multiply that takes **under 5 ms**. Even 50 DRHPs (about 170k vectors, 500 MB) would still take only tens of ms.
- **Exact beats approximate here.** Vector DBs (FAISS, Chroma, Qdrant, pgvector) use approximate nearest-neighbour indexes (HNSW, IVF), which trade a little recall for speed. Below about 1M vectors we don't need that trade, and brute force gives exact results.
- **Fewer moving parts.** Text, page number and vector are in one SQLite file. There's no second store to keep in sync, no server, and no extra dependency. That fits the MVP rules.
- **The bottleneck is somewhere else.** 99% of search time is embedding the query in Ollama. A vector DB would speed up the part that is already under 5 ms.
- **When I'd switch:** past roughly 1M chunks, when metadata filtering is needed at scale (by company, year or section), with many users at once, or with frequent incremental updates. Then I'd use pgvector (keeps SQL) or Qdrant/FAISS.

### Finding: phrasing affects retrieval
The real answer is on **PDF p.110** ("OBJECTS OF THE OFFER … Net Proceeds … proposed to be utilised in the following manner").

| Query | Top-5 pages | p.110 found? |
|---|---|---|
| "What are the objects of the **issue**?" | 117, 465, 477, 3, 117 | ❌ (117 is the end of the same section) |
| "What are the objects of the **offer**?" | 452, 449, 375, 11, 96 | ❌ |
| "How will the net proceeds of the fresh issue be used?" | **110**, 496, 471, 34, 475 | ✅ #1 |

**Why:** the phrase "objects of the offer" appears in about 11 places in a DRHP, in cross-references, boilerplate and procedure sections. A short generic question matches all of those about equally, so the scores bunch up between 0.70 and 0.72. A question that describes the *content* of the answer (use of proceeds) matches the actual section. This shows a known weakness of using only dense retrieval on legal or regulatory documents.

**Possible fixes (not built yet, one step at a time):** hybrid search with keyword BM25 (SQLite FTS5 is built in, so no new library), boosting chunks that contain section headings, query rewriting with the LLM, or retrieving more than 5 chunks and reranking them. We should measure these with a small evaluation set before choosing.

**Interview version:**
> "I embed chunks with nomic-embed-text through Ollama, normalize them, and store them as float32 blobs in SQLite next to the text and page number. Search is one numpy matrix-vector product: exact cosine similarity over 3,400 vectors in under 5 ms. I didn't use a vector DB because at this scale it adds infrastructure without making anything faster; the slow part is embedding the query. I'd move to pgvector or Qdrant past about a million vectors or when I need filtering. Testing showed that dense-only retrieval misses the 'Objects of the Offer' section for a generic question, because that phrase appears in many boilerplate places. That's my motivation for adding hybrid BM25 search."

---

## Step 4: Grounded answers with citations (`rag.py`)

**What we built:** `answer(question)` gets the top 6 chunks, puts each one in the prompt under a header like `[page N]`, and sends them to the LLM with strict rules: answer only from the context, cite `(page X)` after every fact, otherwise reply exactly "Not found in the document.", and copy numbers exactly. After the answer comes back, the code checks that every cited page was actually in the retrieved context. It returns `{answer, not_found, cited_pages, invalid_citations, sources}`.

### Answer model: why Groq `openai/gpt-oss-20b` and not local Ollama
- **Planned:** local Ollama `llama3.1:8b` / `qwen2.5:7b`.
- **What happened:** the dev laptop has 5.9 GB of RAM with about 1 GB free. `llama3` 8B (4.7 GB of weights) was refused ("requires 2.1 GiB, 1.2 GiB available"). Even `qwen2.5:3b` failed to allocate memory while loading onto the GTX 1650.
- **Chosen:** the Groq free API. No card is needed, it's OpenAI-compatible, and it answers in about 1–2 s. Groq has retired its Llama 3.1 models, so we use `openai/gpt-oss-20b`, an open-weights model that follows instructions well. It's called with stdlib `urllib`, so there's no SDK dependency. The model can be changed with `GROQ_MODEL` in `.env`.
- **Kept local:** embeddings and search (nomic on Ollama). Only the question and the 6 retrieved chunks leave the machine, and DRHPs are public documents, so that's acceptable.
- **Fallback:** with no `GROQ_API_KEY` set, the code uses local Ollama `qwen2.5:3b`, so it runs fully offline on a machine with enough RAM.
- **Alternatives:** OpenAI or Claude APIs (paid), Gemini or OpenRouter free tiers (also fine), or a bigger local machine.

### How the design reduces hallucination
| Technique | What it prevents |
|---|---|
| **Retrieval first (RAG)** | The model reads the actual DRHP text instead of answering from what it memorized, which may be outdated or about a different company |
| **"Answer ONLY from CONTEXT"** | Filling gaps with outside knowledge |
| **An explicit "Not found" answer** | Without it, the model tries to be helpful and invents something plausible. Giving it an approved way to say "I don't know" is the single most effective rule. |
| **A `[page N]` header on each chunk + "cite (page X)"** | Every claim is linked to a page a user can check. The page number comes from our data, not from the model's memory. |
| **"Copy numbers exactly, don't calculate"** | Numbers are the riskiest thing to get wrong in financial documents (₹ amounts, share counts) |
| **`temperature=0`** | Randomness. The same question gives the same, most likely answer. |
| **Code checks citations (`invalid_citations`)** | A cited page that wasn't in the retrieved context means the model made something up. The prompt *asks* for good citations; the code *checks* them. |
| **Explicit `num_ctx` (Ollama)** | Ollama otherwise cuts off a long prompt without warning, so the model would answer from partial context |

### Test results (`openai/gpt-oss-20b`)
| Question | Retrieved pages | Answer | Correct? |
|---|---|---|---|
| How will the net proceeds of the fresh issue be used? | 110, 496, 471, 34, 475, 485 | 1. Repayment/pre-payment of borrowings 2. General corporate purposes **(page 110)** | ✅ Matches p.110 word for word |
| What are the objects of the issue? | 117, 465, 477, 3, 117, 462 | "Not found in the document." | ✅ Correct refusal: p.110 wasn't retrieved (see Step 3), and the model didn't guess |
| What is the grey market premium of this IPO? | 176, 461, 182, 460, 1, 228 | "Not found in the document." | ✅ Correct: a GMP is unofficial and never appears in a DRHP |

**What this shows:** generation is now *faithful*, and every remaining failure is a *retrieval* failure. Q2 is the clearest example. The answer is in the document, but retrieval didn't find it, and the model correctly refused instead of making something up. "Not found" can therefore mean either "not in the document" or "not retrieved", and only better retrieval can tell those apart.

**Limitations:** citations are checked at the page level, not per claim (the code doesn't verify that the cited page actually *says* that fact). The prompt guides the model but doesn't guarantee its behaviour. And 6 chunks may miss answers that are spread over many pages.

**Interview version:**
> "Hallucination control works at several levels. First, retrieval, so the model reads the source instead of its memory. Second, a strict prompt: answer only from the context, cite the page after every fact, and use one exact 'Not found' answer, which gives the model an approved way to say it doesn't know. Third, temperature 0. Fourth, a check in code: every cited page must be one we actually retrieved, otherwise it's flagged. In testing it answered the use-of-proceeds question word for word with the right page, and refused on grey market premium, which isn't in any DRHP. The interesting case was 'objects of the issue': the answer is in the document but retrieval missed it, and the model refused instead of guessing. That's the behaviour I want, and it shows the remaining problem is retrieval, not generation."

---

## Step 4b: Hybrid search and neighbour expansion (`store.py`, `rag.py`)

**Problem from Steps 3–4:** for "What are the objects of the issue?", dense-only retrieval missed p.110, so the system answered "Not found".

**What we built:**
1. **Keyword search with SQLite FTS5 (BM25).** An external-content FTS5 table over `chunks.text`, rebuilt after each ingest. The query is lowercased, stopwords are removed, and each word is quoted, so user text can't break FTS syntax. The remaining words are joined with OR.
2. **Domain synonyms.** "issue" and "IPO" also search for "offer", because DRHPs say "Offer" and investors say "issue".
3. **Reciprocal Rank Fusion.** Each retriever returns 50 candidates, and each chunk scores `Σ 1/(60 + rank)` across both lists. Chunks ranked well by both rise to the top.
4. **Small-to-big expansion.** Search runs on small chunks, but the LLM gets each hit plus its neighbouring chunks on the same page, merged into one passage per page.
5. **Prompt and check fixes.** Clearer `=== page X ===` headers, an "ignore page numbers printed inside the text" rule, a citation check that recognizes "pages 6 and 261", and an automatic retry when Groq returns 429 (rate limit).

| Decision | Why | Alternative |
|---|---|---|
| **BM25 next to embeddings** | Dense search captures meaning but blurs exact terms. BM25 rewards exact, rare terms ("objects", "proceeds", section names). Each covers the other's blind spot. | Dense only (missed p.110); a cross-encoder reranker (adds a model and PyTorch) |
| **SQLite FTS5** | Built into Python, no new library, the index lives in the same DB file, and it rebuilds in under 1 s | `rank_bm25` (new dependency, index held in memory), Elasticsearch/OpenSearch (a server) |
| **RRF to merge** | Uses only ranks, so the scores don't need to be on the same scale (cosine 0–1 vs. unbounded BM25). No weights to tune. k=60 is the standard value. | A weighted sum of normalized scores (needs tuning and is fragile), or a learned reranker |
| **A small synonym map** | Fixes the most common vocabulary gap in Indian IPO documents for almost no cost | LLM query rewriting (an extra API call and slower), or nothing |
| **Small-to-big (±1 neighbour)** | Small chunks find precise matches, and the neighbours give the LLM the surrounding text. This fixed the case where the heading chunk was found but the list was in the next chunk. | Bigger chunks (blurs retrieval), sending whole pages (about 1k tokens each, which exceeds the free tier's token limit) |
| **`TOP_K` 6 → 5** | Expansion makes each hit about 3 chunks. 5 hits come to about 2.7k tokens, which keeps us under Groq's 8k tokens per minute | Keep 6 and hit rate limits more often |
| **Retry on 429** | The free tier allows about 3 questions per minute. Retrying makes the app wait instead of crashing. | A paid tier, or a queue |

### Results: before and after
| Question | Dense only (Step 4) | Hybrid + expansion |
|---|---|---|
| Objects of the issue? | ❌ "Not found" (p.110 not retrieved) | ✅ Repayment of borrowings + general corporate purposes (page 110). p.110 ranked dense #8 and BM25 #5, then RRF #3. |
| Net proceeds use? | ✅ page 110 | ✅ page 110, each item cited |
| Promoters? | not tested | ✅ President of India (Ministry of Coal) + NLC India (pages 6, 261) |
| Face value per share? | not tested | ✅ ₹10 (page 97) |
| Grey market premium? | ✅ Not found | ✅ Not found |

**The citation check caught a real error:** in one run the model cited "(page 106)" for the use of proceeds. 106 is the *printed* page number at the top of PDF page 110 (the mismatch noted in Step 1). The check flagged it because page 106 wasn't in the context, and the stricter header and prompt rule fixed it. This shows why citations need checking in code.

**Interview version:**
> "Dense retrieval missed the 'Objects of the Offer' section because the phrase is everywhere in boilerplate and users say 'issue' while DRHPs say 'Offer'. I added BM25 with SQLite FTS5, which needed no new dependency, plus a small synonym map, and merged the two rankings with Reciprocal Rank Fusion. RRF uses only ranks, so I don't have to calibrate cosine against BM25 scores. Then I added small-to-big expansion: search on small chunks, but give the LLM each hit's neighbours, because the heading and the list it introduces were in adjacent chunks. That turned 'Not found' into the correct answer. My citation check also caught the model citing a printed page number instead of the PDF page, which I fixed in the prompt."

---

## Step 5: Streamlit UI (`app.py`, 74 lines)

**What we built:** a sidebar for uploading a PDF. On upload, the app runs ingest and then embedding, with a live progress bar, and skips both if that document is already indexed. A dropdown picks which indexed document to ask about. Questions go through a chat box, and each answer shows the cited pages, a warning if any citation is invalid, and the source passages (the exact text the LLM read) in expandable sections, with the cited ones marked ✅.

| Decision | Why | Alternative |
|---|---|---|
| **Streamlit** | A pure-Python UI in under 100 lines, with chat, upload, progress and expanders built in | FastAPI + React (two codebases), Gradio (similar, but Streamlit is more common in data and ML teams) |
| **Skip re-indexing a known document** | Embedding a DRHP takes about 11 minutes, and Streamlit re-runs the script on every click | Re-index on every upload (unusable) |
| **Document filter in search** | With several DRHPs indexed, answers must come only from the selected one. Implemented as a numpy mask (dense) and a SQL `WHERE` (BM25). | A separate DB per document |
| **Show exactly what the LLM saw** | The user can verify the answer, which is the point of citations. It also makes debugging easy. | Show only the answer |
| **Show invalid citations as a warning** | Surfaces the model's errors to the user instead of hiding them | Silently drop them |
| **Errors shown in the UI, not as a crash** | Groq down, a bad key or a rate limit appears as a clear message | A stack trace |

**Testing:** a headless Streamlit `AppTest` loaded the app, asked "What are the objects of the issue?", and got the correct answer with p.110 marked as cited, with no exceptions. The upload path (ingest, embed, filtered search) was tested separately on a 3-page PDF, which was then deleted.

**Known limitations:** indexing a new DRHP takes about 11 minutes on this laptop, and the user has to wait on the page. The UI is single-user. Each question is answered on its own, without chat memory.

**Interview version:**
> "The UI is about 70 lines of Streamlit. Upload a DRHP, it indexes with a progress bar, then you chat. Every answer shows the cited pages and the exact passages the model read, so the user can verify instead of trusting. Invalid citations show up as a visible warning. Because Streamlit re-runs on every click, I skip re-indexing documents that are already in SQLite."

---

## Step 6: Evaluation (`eval.py`, `eval/questions.csv`)

**What we built:** a set of 10 questions with **hand-written** ground truth, plus a script that runs each one through the full pipeline and scores it:

| Metric | What it measures | How |
|---|---|---|
| **retrieval_hit@k** | Did search find a page containing the answer? | Any `expected_pages` page among the retrieved passages, and at which rank |
| **answer_correct** | Is the answer right? | Every `must_contain` term appears in the answer (after normalization). For `NOT_FOUND` questions, the system must say "Not found". |
| **cited_right_page** | Is the citation useful? | At least one cited page is an expected page |
| **invalid_citations** | Hallucinated citations | Cited pages that weren't in the context (from Step 4's check) |
| **avg_seconds** | Latency, including rate-limit waits | Wall-clock time per question |

Each run writes a per-question file to `eval/runs/<time>_<label>.csv` and appends one summary line to `eval/history.csv`. That line holds the label, model and top_k, so runs can be compared over time.

| Decision | Why | Alternative |
|---|---|---|
| **Ground truth written by a human, not generated** | If the system or an LLM wrote the expected answers, it would be grading itself. Reading the DRHP and writing the answers is what makes the score trustworthy. | Generating question/answer pairs with an LLM (fast, but circular and noisy) |
| **Retrieval and answers scored separately** | Shows *where* a failure happens. A missed page is a search problem; a wrong answer with the right page is a prompt or model problem. Step 4's "objects" bug was exactly this. | Score only the final answer (it can't tell you what to fix) |
| **`must_contain` keyword check** | Deterministic, free, instant, and needs no API calls, which matters on an 8k tokens/minute free tier. Easy to explain. | LLM-as-judge (understands paraphrases, but costs tokens, varies between runs and has its own bias); embedding similarity (vague: wrong numbers can still score as similar); RAGAS (adds a heavy library) |
| **Normalization** (case, dashes, `33,000` → `33000`, `₹ 10` → `₹10`, Unicode spaces) | The model's formatting varies, for example narrow no-break spaces in "NLC India", so plain string matching would fail on answers that are actually correct | Exact match (too strict) |
| **Questions whose answer is "not in the document"** | Checks the refusal behaviour (Step 4). A system that never says "not found" would hallucinate on these. | Only answerable questions (misses a key failure mode) |
| **History file with label, model and top_k** | Every change (chunk size, top_k, model, synonyms) gets a before/after number instead of an opinion | Compare results by memory |

**Self-test (temporary file, since deleted):** 4 questions whose answers I had already verified, plus one deliberately wrong expectation. Results: retrieval 3/3, answers 3/4. The deliberate error was reported with the missing term, the retrieved pages and the model's actual answer, so failures are easy to diagnose.

**Known limitations:**
- 10 questions is a **smoke test**, not a benchmark. One question changes the score by 10 points, so treat small differences as noise.
- The keyword check can be fooled: an answer that contains the right term in a wrong sentence passes, and a correct paraphrase without the term fails.
- `retrieval_hit@k` only checks the *page*, not whether the right *chunk* on that page was found (see Step 4b).

**Interview version:**
> "I built a small evaluation set with hand-written ground truth: expected pages, key terms the answer must contain, and some questions whose answer isn't in the document. The script scores retrieval and generation separately, because 'right page, wrong answer' and 'wrong page' have different fixes. I used a deterministic keyword check instead of an LLM judge because it's free, repeatable and doesn't use the rate-limited API. Every run is logged with its configuration, so each change is measured against the baseline instead of judged by eye. 10 questions is a smoke test, so I'd grow it to 50+ before trusting small differences."

### Baseline results (`openai/gpt-oss-20b`, top_k 5, hybrid + expansion)
Ground truth was taken directly from the PDF text (SQL lookups on the `pages` table), not from the RAG system, so the system wasn't grading itself.

| Run | Retrieval hit@5 | Answers correct | Cited the right page | Invalid citations | Avg latency |
|---|---|---|---|---|---|
| `baseline` (first draft of the ground truth) | 6/9 | 9/10 | 6/9 | 0 | 14.5 s |
| **`baseline-v2` (corrected ground truth): the reference** | **9/9 (100%)** | **9/10 (90%)** | **8/9** | **0** | 12.3 s |

**The ground truth was wrong in 3 places.** All three were corrected after checking the PDF text:
- **Q5/Q6 (lead managers, registrar):** the system cited p.9 and p.14, the *Definitions* pages, which do name all 4 lead managers and KFin Technologies. My expected pages only listed the cover pages (2–3).
- **Q8 (revenue):** the system answered ₹1,726.41 million, which is the **Restated** Fiscal 2026 figure. Operations only began on 1 Jan 2026, so that figure covers one quarter. My expected answer was ₹7,297.81 million, the **Proforma Carved-Out Combined** full-year figure. Both are in the DRHP, so `must_contain` now accepts either (`7297.81|1726.41`).

**What I learned:** writing ground truth is itself error-prone. A failure in the eval has to be checked against the source before it's treated as a system bug.

**The remaining failure, Q6 in v2, is run-to-run variation, not a retrieval bug.** KFin was in the context. Asked 4 more times in a row, the question was answered correctly every time. gpt-oss-20b is a reasoning model, and Groq doesn't guarantee identical output at temperature 0, so a single eval run is accurate to about ±1 question. Possible fixes: run the eval 3 times and report the mean, or use a non-reasoning model for answers.

**A note on Q8:** an expert answer would mention *both* bases. The system picks one. That's a quality gap the keyword check doesn't catch (see Next steps in the README).

**Interview version (results):**
> "On a 10-question hand-labelled set, retrieval found the right page 9/9 times and the answer was correct 9/10, with zero hallucinated citations. The interesting part was the eval itself: 3 of my first-draft labels were wrong. The system had correctly used the Definitions pages, and it found a Restated revenue figure where I'd only listed the Proforma one. I checked each failure against the source before calling it a bug. The one remaining miss was answer variation between runs: correct 4 out of 4 on retries. So with a small set I report results as ±1 and would average multiple runs."


---

# Phase 2: Upgrades

## Upgrade 1: Bigger eval (30 questions, 3 DRHPs, scored by type)

**Concept:** 10 questions on one document is a smoke test. One question changes the score by 10 points, and a pipeline tuned on one DRHP can quietly overfit to that document's layout. A bigger set over several documents, with each question **tagged by type**, shows *which kind* of question fails. An overall score can't show that.

**What we built:**
- **2 new DRHPs** from SEBI in `drhps/`: Sunil Gold (521 pages, jewellery) and Maharashtra Oil (567 pages, edible oil). Together with NLC (power) that makes 3 industries with 3 different layouts and 9,341 chunks.
- **`eval/questions.csv`:** 30 questions, 10 per DRHP. New `doc` and `type` columns: **12 text** (objects, promoters, risks, raw materials, lead managers), **15 number** (revenue, PAT, borrowings, issue size, use of proceeds, percentages), **3 not_found**.
- **`eval.py`:** a per-type table sorted worst-first; `--doc` and `--type` filters; one row per question per run in `eval/results.csv`, and one summary row per run in `eval/history.csv` with `acc_<type>` columns. The old `eval/runs/` files were moved into `results.csv`.
- **Ground truth taken from the PDF text** (regex over the `pages` table), not from the RAG system. Expected pages for number questions = every page that contains the figure. Pages for text questions were checked by hand.

| Decision | Why | Alternative |
|---|---|---|
| 3 DRHPs from different industries | Catches fixes that only work for one document's layout | More questions on NLC alone (cheaper, but blind to overfitting) |
| Tag by type, not just an overall score | An overall 83% hides that numbers pass 100% and text questions 58% | One accuracy number |
| Results in a long CSV (one row per question per run) | Lets you compare any question across runs with a spreadsheet | One file per run (what v1 did, harder to compare) |
| Rejected the Vinir DRHP | Its text layer is damaged: "Hering", "wil", "1 , 040 . 0 0". Text extraction alone can't read it; it would need OCR | Keep it (the eval would measure PDF damage, not RAG quality) |

### Results

| Run | Questions | Retrieval hit@5 | Answers correct | Text | Number | Not found | Invalid citations | Avg latency |
|---|---|---|---|---|---|---|---|---|
| v1 `baseline-v2` (reference) | 10 (1 DRHP) | 9/9 | 9/10 (90%) | - | - | - | 0 | 12.3 s |
| `upgrade1-baseline` (raw) | 30 (3 DRHPs) | 24/27 (89%) | 25/30 (83%) | **7/12 (58%)** | 15/15 | 3/3 | 0 | 18.4 s |
| **after 3 grader/label fixes (offline re-score)** | 30 | **25/27 (93%)** | **27/30 (90%)** | **9/12 (75%)** | **15/15** | **3/3** | 0 | - |

**Text questions fail most, number questions never fail.** Number questions are easy for this design: a figure like "13,419.49" is a rare, exact token, so BM25 finds it, and the prompt says to "copy numbers exactly". Text questions use *different words from the document*, and that's where both retrieval and the model break.

**Every failure was checked against the PDF before counting it as a bug.** 2 were the grader's fault and 1 a label gap, so those were fixed in the eval, not the system:
- **sg-01 (grader):** the answer said "working‑capital" (non-breaking hyphen), but the term is "working capital". `norm()` now turns a hyphen between letters into a space.
- **mo-04 (grader):** the answer correctly said "rain, drought"; the term was "rainfall". It's now `rain`, which still matches "rainfall".
- **sg-02 (label):** the system answered correctly from **p.8 (Definitions)**, which I hadn't listed. It's the same mistake as v1's Q5/Q6. Now `1;8`.

**The 3 real failures, all text questions:**
| Id | Where it failed | What happened | Root cause |
|---|---|---|---|
| **sg-03** "Who manufactures the jewellery?" | Retrieval | It said the company makes it in-house. The risk factor about outsourcing to **Karigars** (p.34–35) was never retrieved. | **Vocabulary mismatch:** the question says "manufactures", the document says "Karigars" / "job work". Neither dense nor keyword search links them. |
| **mo-01** "What are the objects of the offer?" | **Generation** | The full objects table (p.143) was the **#1 passage**, yet the model said "Not found". Reproduced on a re-run. Asked "How will the net proceeds be utilised?", it answered from the same pages. | The heading "Objects of the Offer" is on p.142, and the table on p.143 is titled "Utilisation of Net Proceeds". The strict "only from context" prompt makes the model refuse when the question's words aren't in the passage. |
| **mo-02** "Who are the promoters?" | Retrieval + generation | Listed the 4 **Promoter Group Selling Shareholders** from the Definitions page (p.7) as the promoters. p.1, which lists the 8 promoters, wasn't retrieved. | Similar legal terms ("Promoter" vs "Promoter Group") point to the wrong definition. With 8 names, the list is also spread over several chunks. |

**Run-to-run variation:** a second full run (`upgrade1-baseline-v2`) stopped after 15 questions because Groq's daily limit (200k tokens/day) was used up; each question uses about 3.4k tokens. Those 15 questions matched the offline re-score exactly, including sg-03 failing in the same way, so the numbers above look stable. Nothing from the partial run was saved. **Lesson:** a 30-question run takes about half the free daily budget, so allow about 2 full runs per day.

**Other bugs found while building the eval:**
- **`norm()` bug:** `(₹|rs\.?)` replaced "rs" *inside words* ("Karigars for" became "kariga₹for"), and 3 NLC pages wrongly counted as containing "₹10". Fixed with `\brs\b`. v1's scores didn't change, but its expected pages were recomputed.
- **Ingest killed by the shell:** piping `python ingest.py | Select-Object -First 2` ended the process after 2 lines of output. Sunil Gold was re-ingested. Never truncate the output of a long-running script with a pipe.
- **The DRHP itself is inconsistent:** Sunil Gold's PAT appears as both ₹934.22 and ₹934.06 million. Both are accepted.

**What didn't improve:** the system didn't change in this upgrade; only the measurement did. Text accuracy went from "looks fine" (v1, 9/10) to a measured **75%**. That's the point: the next upgrades target the text gaps.

**Next upgrade candidates (from this data):** (1) **query rewriting**: have the LLM expand the question into the document's words ("objects" → "utilisation of net proceeds", "manufactures" → "Karigars / job work") before searching; (2) a prompt rule: "a section heading may differ from the question's wording". Both target text questions, which is where the failures are.

**Interview version:**
> "My first eval was 10 questions on one document, which is a smoke test. I grew it to 30 questions over 3 DRHPs from different industries, tagged each one as text, number or not-found, and scored accuracy per type. Overall it was 90%, but the breakdown showed numbers at 100% and text questions at 75%. Numbers are exact tokens that BM25 finds easily. Text questions fail on vocabulary: the user says 'objects of the offer' and the table is titled 'Utilisation of Net Proceeds'. One case was a generation failure: the right table was the top passage and the model still said 'not found' because the words didn't match. Before counting any failure I checked it against the PDF, and 3 of the 5 were grader or label bugs, not system bugs. That tells me the next upgrade should be query rewriting, not a bigger model."

---

## Upgrade 2: Tables, charts and answer checks

**What we built**
- **Page classification:** each page is checked for figures, large images and missing text, so slow extractors run only where needed.
- **Tables:** PyMuPDF `find_tables()`, plus code that joins split headers and columns. 844 table chunks. Search sees a short summary built by code (caption, columns, row labels); the LLM reads the full markdown table.
- **Charts:** `qwen3.8-27b` on Groq describes chart regions and scanned pages. The job is resumable.
- **Sections:** every chunk stores its DRHP section, which is also in the keyword index and the prompt.
- **Checks:** figures in the answer must appear in the cited pages; a second model looks for unsupported claims.
- **Around it:** FastAPI, Docker, request log, 18 unit tests, one config file.

**Results** (same questions and labels for both versions)

| Type | v1 | v2 |
|---|---|---|
| Text | 9/12 | 10/12 |
| Number | 15/15 | 14/15 |
| Not found | 3/3 | 3/3 |
| Table (new) | 8/10 | 10/10 |
| Image (new) | not run | 6/6 |

- **Fixed:** sg-03 (Karigars), mo-01 (objects of the offer), nlc-12 (Net Debt/EBITDA), mo-12 (v1 quoted a competitor's ROCE).
- **Still failing:** mo-02 (promoters confused with the promoter group).
- **New failures:** nlc-06 (registrar: the text is in the context, but the model refuses, 5 out of 5 retries) and mo-09 (gives the share of revenue, 73.06%, instead of the share of expenses, 77.11%). Two extra prompt rules did not fix either, so they were removed.

**Label changes:** mo-02 now accepts every page that lists all 8 promoters (v1 still fails it). mo-03 accepts "soya bean" and p.303. The logged run (42/46) was made before the mo-03 change; re-scored it is 43/46.

**What did not help**
- **Query rewriting:** the first prompt made the model invent section numbers ("Section 5.2") and lost a page. A better prompt matched plain hybrid search but did not beat it.
- **Reranking:** MiniLM lost one page, TinyBERT three. Fusing MiniLM with the hybrid rank raised MRR from 0.86 to 0.90 but found no extra page, at 5 s per search on this laptop.
- Both remain as switches in `config.py`, off by default. The section labels and table summaries had already closed most of the gap they were meant to close.

**What to watch**
- On NLC p.177 the vision model copied the values correctly but placed some under the wrong year. The prompt was tightened afterwards, but the 55 pages already described used the old one.
- 47 chart pages (32 Maharashtra Oil, 15 Sunil Gold) are still pending because of the daily token limit.
- The claim check ran on about half of the scored answers before its daily limit. It flagged nothing, including one wrong answer (mo-02), so its value is not shown yet.
- 5 of the 6 image questions can only be answered from the picture; mo-17 also has its figure in the page text.

**Next:** test a larger answer model on the 3 failures, which are all generation or definition errors rather than extraction errors.

---

## Upgrade 3: IPO analysis, red flags and PDF report

**What we built:** `analysis.py` (five overview topics, financial trends, red flags, summary), `report.py` (PDF made with PyMuPDF, no new library) and an "IPO analysis" page in the UI. Results are saved in SQLite, so a document is analysed once.

**First real run (Sunil Gold, 27,730 tokens):** the facts checked by hand against the PDF were correct (EPS, return on net worth, peer figures, tax cases, cash flow), but the run exposed five problems:

| Problem | Fix |
|---|---|
| The summary swapped two years: it gave operating cash flow as (71.30) for FY2025 and (643.17) for FY2026. Both figures are on the page, so the figure check passed it. | The LLM now picks checked statements by number and cannot rewrite them |
| Four statements were dropped and only one financial metric survived. The reason was not logged; the likely cause is the printed page number being cited. | Python looks for the figures on the other retrieved pages and corrects the page; drops are logged |
| Cash flow growth of -46,371% | No growth rate for cash flow |
| Steps read unrelated pages (IPO structure read "Offer Procedure") | Each topic searches only its own DRHP sections |
| "No contingent liabilities" listed as a red flag | The prompt skips anything reported as nil |

**Left out on purpose:** an overall score such as 7.2/10, because its weights would be arbitrary, and a cheap/expensive rating, because the offer price is not set in a DRHP.

**Not done yet:** the corrected version has only been tested with stubbed model replies, because the daily token limit was used up. It still needs a real run and a check against the PDF on all three DRHPs.

---

## Verification: resume claims checked on one DRHP (NLC, 2 Jan 2027)

**What we did:** checked each resume claim against the code, then ran the 16 NLC questions once (`nlc-only-verify`). Only NLC was run, to save Groq calls. Search was scored first with `--retrieval-only`, which uses local Ollama and no Groq calls.

| Measure (NLC only) | Result |
|---|---|
| Right page retrieved | 15/15 |
| Answers correct | 15/16 (text 3/4, number 5/5, table 3/3, chart 3/3, not found 1/1) |
| Cited a right page | 13/15 logged, 14/15 after the fix below |
| Cited a page that was not retrieved | 0 |
| Groq tokens | 58,447 (average 3,653 per question) |

**Accuracy did not change:** NLC was also 15/16 in the `v2-tables-images` run. The 98% and 93% figures come from that 46-question run over all three DRHPs and were not re-measured here.

**Bug found:** on nlc-16 the model cited `【174】` instead of `(page 174)`. The page was right, but `cited_pages()` only read the word "page", so the citation was not checked or shown in the UI.

- **Fix:** `checks.py` now reads both formats, with a unit test. The saved answer was re-scored without calling Groq.
- **Why in code:** the prompt already asks for `(page X)` and the model still drifted. Parsing is free and repeatable.
- **Alternative:** a stricter prompt, which costs a new eval run and gives no guarantee.

**Still failing:** nlc-06 (registrar). Page 14 is retrieved and contains "KFin Technologies Limited", but the model says "Not found". It is a generation error, not a search error.

**Docker:** the image was rebuilt and both containers started. From inside the API container, `/health`, `/documents`, the 404 for an unknown document and one NLC search (through Ollama on the host) all worked. No Groq question was asked from a container.

**Interview version:**
> "I score search and answers separately. Search costs nothing to test because embeddings run locally, so I only spend API calls on the answer step. On one DRHP, search found the right page every time and 15 of 16 answers were correct. The run also showed my citation check missing a second citation format the model sometimes uses, so I fixed the parser and added a test."

---

## Upgrade 3b: making the IPO analysis finish (NLC, 2 Jan 2027)

**Concept:** `gpt-oss-20b` is a reasoning model. It thinks in hidden text first, and that text counts as output. It is like an exam with a fixed number of pages where the rough work uses the same pages as the answer.

**Problem:** the analysis stopped with `json_validate_failed` and an empty `failed_generation`. One raw reply showed why: it ended with `finish_reason: length`, with 2,046 of 2,048 tokens used for reasoning and no answer.

**What we built**
- **Output limit of 3,500 tokens** for analysis steps (`ANALYSIS_REPLY_TOKENS`). Prompt and reply together must stay under the free tier's 8,000 tokens a minute.
- **A different second try:** without JSON mode, with the JSON read out of the text. Repeating the same request at temperature 0 was unlikely to help.
- **Finished steps stay in memory**, so trying again after a failure does not pay for them twice.
- **Loss check:** a statement that calls a figure a loss is dropped unless the source prints it in brackets or calls it a loss.
- "Operating EBITDA" is now treated as EBITDA, so the margin is calculated.

**Alternative rejected:** `reasoning_effort: low`. It cut reasoning from 1,861 to 223 tokens on the financials step, but reported the half-year to September 2026 as Fiscal 2026. The normal setting matched the PDF.

| Run on NLC | Result |
|---|---|
| Before | Stopped with the JSON error |
| Second try without JSON mode only | Stopped at step 7 of 8 |
| With the 3,500-token limit too | Finished, 32,947 tokens; red flags still needed the second try |

**Checked against the PDF:** the metrics, offer size, shareholding, customer share, arbitration and tax figures matched. Two statements were wrong, although their figures are on the cited page:

| Wrong statement | Truth | Caught now? |
|---|---|---|
| "Loss of ₹1,516.08 million in fiscal 2026" (picked as the top concern) | Profit for the six months to September 2026 | Yes, by the loss check. The claim checker (`gpt-oss-120b`) also caught it |
| "P/E of Juniper is 0.83" | 0.83 is the EPS; the P/E is 294.54 | No. The claim checker missed it too |

Both were removed by hand from the saved NLC analysis, with one question based on the false loss.

**What did not improve:** the figure check still cannot tell whether a figure has the right label or period. `eval.py` was not re-run: it does not cover the analysis, and the Q&A code path did not change. The analysis has still been checked on two DRHPs only, by hand.

**Next:** run the claim checker on every analysis step. It found one of the two errors, and it uses a different model from the one that writes the answers.

**Interview version:**
> "My analysis step failed with an empty JSON error. Instead of just retrying, I looked at one raw response: the model had used its whole output budget on hidden reasoning. I raised the limit within the rate limit. I also tested lower reasoning effort, which was cheaper but mixed up a half-year with a full year, so I rejected it. Checking the output by hand then showed a profit reported as a loss, so I added a check for that."

---

## Upgrade 4: make the pipeline visible (2 Jan 2027)

**Concept:** a citation is only useful if the reader can check it quickly. Showing the page beats naming it, as a photo of a receipt beats "I paid".

**What we built**
- **Proof:** `viewer.py` shows the cited PDF page with matching figures and phrases highlighted (four words in a row, so common words do not match).
- **Checks:** every answer shows the three check results. A refusal is shown as a result, not as an error.
- **How it works:** a page with the problem, the results, the steps, and a live comparison of both searches and their fusion. It makes no LLM call.
- **Example questions** for text, number, table, chart and refusal.

**Why hybrid search, measured** (right page in the top 5 chunks, 15 answerable NLC questions, no LLM):

| Search | Right page | MRR |
|---|---|---|
| Embeddings only | 12/15 | 0.55 |
| BM25 only | 13/15 | 0.70 |
| **Combined (RRF)** | **15/15** | **0.82** |

**Speed in Docker:** two checks read the whole database on every click, about 4 s each through the shared folder. Two partial indexes cut them to about 0.02 s. Vectors now load once when the app opens; before, the first question waited 19 s.

**Alternative rejected:** a React front end. It would add a second codebase without making the answers better.

**Evaluation:** NLC search is unchanged (15/15, MRR 0.82). Answers were not re-scored, because the prompt and the passages are the same. Three questions were asked in Docker (table, chart, refusal) and all were correct.

**What did not improve:** accuracy. This upgrade changes what people can see, not what the model knows. Words inside charts cannot be highlighted.

**Interview version:**
> "Users shouldn't have to trust a page number, so the app shows the page itself with the evidence highlighted. I also measured each search method alone: embeddings found 12 of 15 pages, BM25 13, and together all 15."
