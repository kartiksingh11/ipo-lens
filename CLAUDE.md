# IPO Lens

Resume project for an AI engineer role (3 yrs exp).

**Goal:** ask questions about an IPO DRHP PDF and get answers with page citations.

## Rules

- Build a **simple MVP only**. Max ~5 Python files.
- Few libraries: `pymupdf`, `ollama`, `numpy`, `streamlit`, `sqlite3` (built-in). Do not add others without asking.
- Free only. Runs on Windows:
  - Embeddings: local Ollama with `nomic-embed-text`
  - Answers: **Groq free API** (`openai/gpt-oss-20b`), key in `.env` as `GROQ_API_KEY`; called with stdlib `urllib` (no SDK).
    Fallback when no key: local Ollama `qwen2.5:3b`. The dev laptop (5.9 GB RAM, GTX 1650 4 GB) can't run 8B models locally.
  - Don't download new Ollama models without asking.
- Work **one step at a time**. Stop after each step and wait for the user.
- For every step, explain:
  1. What we built
  2. Why this choice
  3. What the alternative was
  4. How to explain it in an interview
- Write the reasons into `docs/decisions.md` as you go (one section per step).

## Phase 2: Upgrades (v1.0.0 MVP is done and on GitHub)

- Improve **one upgrade at a time**. Same constraints: simple, few libraries, local and free (Ollama, SQLite), Windows.
  Answers stay on the Groq free tier (the laptop can't run an LLM); everything else stays local.
- For each upgrade, in this order:
  1. **Teach the concept** in plain words first (what problem it solves, how it works, an analogy if useful).
  2. **Build** it.
  3. **Re-run `eval.py`** with a clear `--label`.
  4. **Log before/after scores and the WHY** in `docs/decisions.md` (a new "Upgrade N" section), including what didn't improve.
- An upgrade only counts as an improvement if the eval shows it. Report regressions and noise honestly.
- Stop after each upgrade and wait for the user.
