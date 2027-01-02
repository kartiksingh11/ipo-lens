# IPO Lens: Interview Guide

## 1. The 30-second pitch

> "An IPO prospectus is a 500-page legal document. IPO Lens lets you ask it a question and shows the exact page that proves the answer. It's a RAG application: it searches by meaning and by exact words, merges the two rankings, and the model may answer only from what was found. Code then checks the citations and figures, and it refuses when the answer isn't there. On 46 questions I labelled by hand across three prospectuses, it found the right page 98% of the time and answered 93% correctly."

## 2. The 3-minute demo

Open the app 1 minute early: the first load reads the search index (about 20 seconds in Docker). Use `nlc_dhrp.pdf`.

| Step | Do | Say |
|---|---|---|
| 1 | Click the **Table** example | "The answer is 1.99. Here are three automatic checks, and this is the actual page with the row highlighted." |
| 2 | Click **Clear chat**, then the **Chart** example | "This number exists only inside a picture. A vision model described the chart when the PDF was indexed." |
| 3 | Click **Clear chat**, then **Not in the document** | "Grey market premium is never in a prospectus. It refuses instead of guessing." |
| 4 | Open **How it works** and scroll to the search comparison | "Meaning search misses this page, keyword search puts it fifth, and the combination puts it second. That's why I use both." |

Each question uses about 4,000 Groq tokens (the free limit is 200,000 a day). Step 4 uses none, so it still works if Groq is down.
Do not run **IPO analysis** live: it takes minutes and about 33,000 tokens. The saved NLC result opens at once.

## 3. Each resume line, explained

**"End-to-end RAG with page-level citations, extracting text, tables and charts"**
- *What:* `ingest.py` reads each page. Tables become clean markdown, and a vision model describes charts.
- *Why:* chunks never cross a page, so every chunk has exactly one page to cite.
- *Alternative:* plain text extraction. It scored 8/10 on table questions; table extraction scored 10/10.

**"Hybrid search with Reciprocal Rank Fusion, section-aware chunking and context expansion"**
- *What:* embeddings find meaning, BM25 finds exact words, and RRF merges them by rank.
- *Why:* each one misses pages that the other finds. On 15 NLC questions: embeddings 12, BM25 13, combined 15.
- *Section-aware:* each chunk stores its section, such as Risk Factors, and the section is searchable and shown to the model.
- *Context expansion:* search on small chunks, then give the model the neighbouring text too, so a heading stays with its list.
- *Alternative:* a reranker. I tested it: 5 seconds slower and no extra pages found, so it is off.

**"Reduced hallucination risk: prompt, refusal, automated checks"**
- *What:* the prompt asks; the code checks. Cited pages must have been retrieved, figures must be in the source, and a second model reviews the claims.
- *Why:* a prompt alone is a request, not a guarantee.
- *Limit:* the checks confirm that a figure is on the page, not that it is the right row.

**"93% on a 46-question evaluation set; Docker; Pytest"**
- *What:* `eval.py` scores search and answers separately, per question type.
- *Be precise:* the logged run scored 42/46. One more answer was correct but said "soya bean", which the labels did not accept, so 43/46.
- *Docker:* one image, two services (API and UI). The database stays on a mounted folder and the API key is passed in at run time.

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

### Found while finishing the project

**11. The analysis failed with an empty JSON error**
- **Root cause:** the model used 2,046 of its 2,048 output tokens on hidden reasoning, so no answer was left. I found it by reading one raw response.
- **Fix:** a higher output limit that still fits the rate limit. I also tested less reasoning: it was cheaper but confused a half-year with a full year, so I rejected it.

**12. A correct citation was not recognised**
- The model sometimes writes `【174】` instead of `(page 174)`. The parser now reads both, with a test.

**13. Every click took 4 seconds in Docker**
- **Root cause:** two small checks read the whole 70 MB database, which is slow through Docker's shared folder on Windows.
- **Fix:** two partial indexes. The queries went from about 4 s to 0.02 s. The search index now loads once, when the app opens.


## 5. How the results improved

| Question type | v1 (text only) | v2 (text, tables, charts) |
|---|---|---|
| Text | 9/12 | 10/12 |
| Number | 15/15 | 14/15 |
| Table | 8/10 | 10/10 |
| Chart | not measured | 6/6 |
| Not in the document | 3/3 | 3/3 |

One number question got worse (it quotes a share of revenue instead of a share of expenses). Say so if asked.

## 6. Limitations (say them before you're asked)
1. **Small evaluation:** 46 questions, so one question moves the score by about 2 points. I wrote the labels myself.
2. **Three known wrong answers:** the NLC registrar (right page found, model still refuses), the Maharashtra Oil promoters, and one percentage.
3. **Checks are about presence, not meaning:** a real figure with the wrong label can pass.
4. **Charts:** the vision model can misplace a value, so the app asks users to verify. 47 chart pages in the other two DRHPs are not processed yet.
5. **IPO analysis is experimental:** in a hand check of one report, two statements used a real figure with the wrong meaning.
6. **Free tier:** about 2 questions a minute, and the retrieved passages go to a cloud API.
7. **No chat memory**, and the app is built for one user.

## 7. What I'd do next
1. Test a larger answer model on the three known failures: the right page was found in most of them, so a bigger model is the likely fix.
2. Grow the evaluation to 100+ questions, labelled by a second person.
3. Check every claim against its row and period, not just its page.
4. At scale: PostgreSQL with pgvector, a job queue for indexing, and user accounts.

## 8. Likely questions, with short answers

**Q: How do you prevent hallucination?**
I reduce it, in layers: retrieve first, answer only from the context, allow "Not found", then check citations and figures in code. I don't claim it's zero.

**Q: Why hybrid search?**
Embeddings understand meaning but blur exact terms. BM25 rewards exact words but misses synonyms. I measured each alone: 12 and 13 out of 15, against 15 combined.

**Q: What is Reciprocal Rank Fusion?**
Each list gives a chunk 1 / (60 + its rank), and I add them up. It uses only ranks, so the two kinds of score never need to be compared.

**Q: Why no vector database?**
About 10,000 vectors fit in memory, and an exact search takes milliseconds. SQLite holds the text, vectors and keyword index in one file. I'd move to pgvector for many users or millions of chunks.

**Q: Why not LangChain?**
The pipeline is small, and writing it myself means I can explain and debug every step.

**Q: Why not put the whole PDF in the prompt?**
It is about 2.2 million characters, far beyond the free tier. Retrieval is cheaper, faster, and tells me which page to cite.

**Q: How did you choose the chunk size?**
800 characters is about one paragraph: big enough to keep a fact with its label, small enough to stay on one topic. It is a sensible starting point; I have not tuned it.

**Q: How do you know it works?**
Hand-labelled questions, scored by type, with search and answers measured separately. I checked every failure against the PDF, and some were mistakes in my labels.

**Q: What was the hardest bug?**
Right page, wrong chunk: a heading and its list were split into two chunks. Searching small chunks but sending the neighbours fixed it.

**Q: Why a cloud model?**
My laptop has 6 GB of RAM. Embeddings and search stay local, and the model is behind one file, so it can be swapped.

## 9. Numbers to remember

| | |
|---|---|
| Documents | 3 DRHPs, 1,609 pages |
| Chunks | 10,239 (text, tables and charts) |
| Evaluation | right page 42/43 (98%), answers 43/46 (93%) |
| Hybrid search on NLC | embeddings 12/15, BM25 13/15, combined 15/15 |
| Answer time | about 3 s once the index is loaded |
| Tests | 36 unit tests |
