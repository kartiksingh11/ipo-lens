# IPO Lens: Interview Brief

## 1. The 30-second pitch

> "IPO Lens answers questions about Indian IPO prospectuses (DRHPs), which are 500+ page legal documents, with **a page citation on every fact**. It uses hybrid retrieval (BM25 + embeddings, merged with Reciprocal Rank Fusion) and a strict grounding prompt, and the code checks that every cited page was actually retrieved. On a hand-labelled evaluation set it found the right page 9/9 times, answered 9/10 correctly and produced **zero hallucinated citations**. Most of what I learned came from things that broke, and I found each one by testing, not by guessing."

## 2. Architecture (one breath)

```
PDF → pages (PyMuPDF) → 800-char chunks, 150 overlap, never cross a page → SQLite
    → nomic-embed-text vectors (local Ollama) + FTS5 keyword index
Question → dense (numpy cosine) + BM25 → RRF → top 5 → add neighbouring chunks
    → strict prompt → LLM (Groq gpt-oss-20b, temp 0) → code checks the citations → Streamlit UI
```

**Stack:** 5 Python files, 4 libraries (pymupdf, ollama, numpy, streamlit), SQLite, free tools only.

## 3. What we built, and why

| Step | Choice | Why | Alternative I rejected |
|---|---|---|---|
| Ingest | PyMuPDF, page by page | Fast; the page number is saved from the start, so citations come from the data | pdfplumber (slow), LlamaParse (paid) |
| Chunk | 800 characters / 150 overlap, never cross a page | One topic per chunk with enough context; every chunk has exactly **one** page to cite | Bigger chunks blur the embedding; cross-page chunks make the citation ambiguous |
| Embed | nomic-embed-text, normalized float32 in SQLite | Free and local; cosine becomes a dot product; 10 MB in total | OpenAI embeddings (paid), sentence-transformers (needs PyTorch) |
| Search | numpy brute force, **no vector DB** | 3.4k vectors take under 5 ms and the results are exact; the slow part is embedding the question | FAISS/Chroma/Qdrant: worth it past about 1M vectors or when filtering at scale |
| Hybrid | FTS5 BM25 + RRF (k=60) | Covers dense search's blind spot for exact terms; RRF needs no score calibration | Weighted score sum (fragile), reranker (heavy) |
| Generate | Strict prompt + "Not found" + temp 0 + code-checked citations | Several layers of defence against hallucination | Trusting the prompt alone |
| UI | 74-line Streamlit app | Shows the answer, the cited pages and the exact passages the model read | FastAPI + React (two codebases) |
| Eval | Hand-labelled set, retrieval and answers scored separately | Shows *where* a failure happens; every run is logged | LLM-as-judge (costs tokens, varies between runs) |

## 4. What went wrong and how testing caught it ⭐ (the core of the interview)

Format: **symptom → how I found it → root cause → fix → evidence.**

### Retrieval and grounding

**1. The right section wasn't found ("objects of the issue")**
- **Symptom:** the system answered "Not found", but the answer is on p.110.
- **Test:** I asked the same question 3 ways. Only *"How will the net proceeds be used?"* found p.110.
- **Root cause:** "objects of the offer" appears on 11 pages of boilerplate, so the scores bunched up at 0.70–0.72. There's also a vocabulary gap: users say *issue*, DRHPs say *Offer*.
- **Fix:** BM25 keyword search (SQLite FTS5, no new library), a synonym map (issue/IPO → offer), and RRF to merge the two rankings.
- **Evidence:** p.110 went from outside the top 5 to **#3** (#8 in embedding search, #5 in keyword search).

**2. The right page, but the wrong chunk**
- **Symptom:** after the hybrid fix, the answer described the *Memorandum of Association* objects, not the use of IPO money.
- **Root cause:** retrieval found the chunk *after* the list. The heading and the list it introduces were in adjacent chunks.
- **Fix:** **small-to-big** expansion: search on small chunks, but send the LLM each hit with its neighbouring chunks, merged into one passage per page.
- **Evidence:** correct answer: borrowings + general corporate purposes (page 110).

**3. The model cited the printed page number instead of the PDF page**
- **Symptom:** it cited "(page 106)" for content on PDF page 110.
- **How it was caught:** the **citation check in code** flagged page 106 because it wasn't in the retrieved context. That's why the check exists.
- **Root cause:** the page text begins with the printed number "106". I had noted this mismatch in Step 1 (PDF p.10 = printed p.6).
- **Fix:** clear `=== page X ===` headers and a rule: "ignore page numbers printed inside the text".
- **Evidence:** the re-run cited (page 110) on each item.

**4. Valid citations weren't recognized**
- The model wrote "pages 6 and 261", and my pattern only matched "(page X)". I loosened the pattern and made the prompt's citation format stricter.

### Infrastructure

**5. The local LLM ran out of memory**
- **Symptom:** llama3 8B was refused ("needs 2.1 GiB, 1.2 GiB available"). Then qwen2.5 3B failed while loading onto the GPU.
- **Diagnosis:** I checked RAM and the GPU: 5.9 GB of RAM with about 1 GB free, and a GTX 1650 with 4 GB. Even when a model runs on the GPU, it needs free system RAM while loading.
- **Fix:** answers come from the **Groq free API**; embeddings and search **stay local**; Ollama remains as an offline fallback.
- **Trade-off I state openly:** the chunks leave the machine. That's acceptable because DRHPs are public. For confidential documents I'd keep everything local on better hardware.

**6. The planned model had been retired**
- Groq returned 404 for `llama-3.1-8b-instant`. I listed the models available to the key through the API, moved to `gpt-oss-20b`, and made the model a config setting.

**7. Rate limits (429)**
- The free tier allows 8k tokens per minute, about 3 questions. I added a retry that waits as Groq instructs, and cut top_k from 6 to 5 because expansion makes each hit about 3 chunks (~2.7k tokens).

### Evaluation

**8. My own ground truth was wrong (3 of 10)**
- **Q5/Q6:** the system cited p.9 and p.14 (the Definitions pages), which I had missed. Both pages really do contain the answers.
- **Q8:** the system said ₹1,726.41 Mn (**Restated**: the company only operated from 1 Jan 2026). I had expected ₹7,297.81 Mn (**Proforma** full year). Both are valid.
- **Fix:** I checked every failure against the PDF *before* calling it a bug, then corrected the labels and allowed alternatives (`7297.81|1726.41`).
- **Lesson:** *an eval failure is a hypothesis, not a verdict.*

**9. Answers that vary between runs**
- Q6 failed once even though the answer was in the context. Re-running it 4 times gave 4/4 correct. gpt-oss is a reasoning model and isn't fully deterministic even at temperature 0, so a single run is accurate to about **±1 question**.

**10. False failures from formatting**
- The model wrote narrow no-break spaces (`NLC\u202fIndia`) and "₹10" vs "₹ 10". I added text normalization to the eval matching.

### Performance and gotchas
- **`sort=True` in PyMuPDF:** 58 s vs 8 s. I measured it, saw no gain in reading order, and dropped it.
- **nomic needs task prefixes** (`search_document:` / `search_query:`). Leaving them out quietly hurts retrieval.
- **Ollama's `num_ctx`:** a prompt longer than the context window is cut off without warning, so I set it explicitly.
- **Embedding is resumable:** it commits per batch, so the 11-minute job survives an interruption.

## 5. How the results improved

| Stage | "Objects of the issue" | Citations | Eval |
|---|---|---|---|
| Dense only | ❌ Not found (p.110 not retrieved) | Correct, but only page-level | none |
| + Hybrid BM25 + RRF | ⚠️ Right page, wrong chunk | — | none |
| + Small-to-big expansion | ✅ Correct | ⚠️ Printed page cited once | none |
| + Header/prompt fix | ✅ | ✅ 0 invalid | — |
| **Final** | ✅ | ✅ | **Retrieval 9/9 · Answers 9/10 · 0 hallucinated citations** |

## 6. Limitations (say them before you're asked)
1. **Tables are flattened** to text, so financial statements lose their row and column structure.
2. **Citations are checked per page**, not per claim: the code doesn't verify that the page actually *says* the fact.
3. **When a figure has two bases** (Restated vs Proforma), the answer may give only one.
4. **The eval is small:** 10 questions, ±1 run-to-run variation. It's a smoke test, not a benchmark.
5. **The free tier:** about 3 questions a minute, and the chunks are sent to a cloud API.
6. **Indexing is slow:** about 11 minutes per 500-page DRHP on a laptop (a one-time cost).
7. **No chat memory**, and the app is single-user.

## 7. What I'd do next, measured with `eval.py`
1. 50+ questions, each run 3 times, reporting the mean.
2. Table-aware extraction (`find_tables`) for the financial pages.
3. Prompt rule: "if a figure is reported on more than one basis, give all of them".
4. A cross-encoder reranker on the top 20; per-claim citation checks (an NLI model or LLM verification).
5. At scale: pgvector or Qdrant with metadata filters (company, section, year).

## 8. Likely questions, with short answers

**Q: How do you prevent hallucination?**
Retrieval first; answer only from the context; an exact "Not found" answer; temperature 0; and a **code check** that every cited page was retrieved. The prompt *asks*; the code *checks*.

**Q: Why no vector database?**
3.4k vectors take 10 MB, and brute-force search is exact in under 5 ms. A vector DB would speed up the part that's already fast. I'd switch past about 1M vectors or when I need filtering.

**Q: Why hybrid search?**
Embeddings capture meaning but blur exact terms. BM25 rewards rare, exact words. I measured dense search missing a key section, and hybrid fixed it. RRF uses only ranks, so the two scores don't need calibrating against each other.

**Q: How did you choose the chunk size?**
800 characters is about one paragraph: big enough to keep a fact with its label, small enough to stay on one topic. Chunks never cross a page, so citations stay exact. It's a starting point to tune with the eval, not a fixed truth.

**Q: How do you know it works?**
A hand-labelled eval that scores retrieval and answers separately, logged per run. I also checked every failure against the source, which caught 3 labelling errors of mine.

**Q: What was the hardest bug?**
Right page, wrong chunk. Retrieval *looked* successful, but the heading and its list were split across chunks. Small-to-big expansion fixed it without making the chunks larger.

**Q: Why the cloud LLM if the goal was local?**
The hardware couldn't run it: 5.9 GB of RAM. I kept embeddings and search local, made the LLM swappable, and kept Ollama as a fallback. DRHPs are public, so sending chunks out is acceptable here.

## 9. Numbers to remember

| | |
|---|---|
| Document | 521 pages, 2.2M characters |
| Chunks | 3,353 (800 chars / 150 overlap) |
| Vectors | 768 dimensions, float32, ~10 MB |
| Search | under 5 ms numpy, ~200–600 ms including embedding the question |
| Indexing | ~11 min (once per document) |
| Answer | ~2 s (Groq) |
| Eval | retrieval 9/9 · answers 9/10 · 0 invalid citations |
| Code | 5 Python files, 4 libraries |
