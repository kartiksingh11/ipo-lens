"""All settings in one place."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ---------- paths ----------
DB_PATH = Path("data/ipo_lens.db")
UPLOAD_DIR = Path("data/uploads")
PDF_DIRS = (UPLOAD_DIR, Path("."), Path("drhps"))  # where cited pages are looked up
MODEL_DIR = Path("data/models")
REPORT_DIR = Path("data/reports")
LOG_PATH = Path("data/logs/requests.jsonl")

# ---------- models ----------
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
ANSWER_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")          # writes the answer
HELPER_MODEL = os.environ.get("GROQ_HELPER_MODEL", "openai/gpt-oss-120b")  # rewrites queries, checks claims
VISION_MODEL = os.environ.get("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")     # describes charts
LOCAL_MODEL = "qwen2.5:3b"                                                 # used when no Groq key is set
EMBED_MODEL = "nomic-embed-text"
RERANK_MODEL = "ms-marco-MiniLM-L-12-v2"

# ---------- chunking (characters) ----------
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
MIN_CHUNK = 50
MAX_TABLE_CHARS = 2500  # longer tables are split into parts

# ---------- retrieval ----------
CANDIDATES = 50            # results each search passes to rank fusion
RRF_K = 60                 # standard Reciprocal Rank Fusion constant
RERANK_POOL = 20           # fused results passed to the reranker
USE_QUERY_REWRITING = False  # optional steps, see "Results" in the README
USE_RERANKER = False
TOP_K = 5                  # chunks kept for the answer
MAX_CONTEXT_CHARS = 12000  # upper limit on text sent to the answer model

# ---------- IPO analysis ----------
# The model's hidden reasoning counts as output. With Groq's default limit of 2,048 tokens it could use
# them all and return nothing. Prompt + reply must stay under the free tier's 8,000 tokens a minute.
ANALYSIS_REPLY_TOKENS = 3500
