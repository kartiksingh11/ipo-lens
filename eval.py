"""Evaluate IPO Lens against hand-written questions and answers, scored per question type.

Usage:
    python eval.py --label baseline-v2       # all questions in eval/questions.csv
    python eval.py --label x --type number   # only one type
    python eval.py --label x --doc nlc_dhrp.pdf
    python eval.py --label x --retrieval-only [--rewrite] [--rerank]   # compare search settings

questions.csv columns (fill in by hand, from reading the PDF yourself):
    id               unique id, e.g. nlc-01
    doc              document name as indexed (the PDF file name)
    type             text | number | table | image | not_found
    expected_pages   PDF page numbers that contain the answer, separated by ";"  e.g. 110 or 6;261
                     (the page number in the PDF viewer, not the number printed on the page)
                     leave empty if the answer is not in the document
    expected_answer  the answer in your own words (for people reading the results)
    must_contain     key terms a correct answer MUST include, separated by ";"
                     use | for acceptable alternatives, e.g. 7297.81|1726.41
                     write NOT_FOUND if the document does not contain the answer

Outputs:
    eval/results.csv  one row per question per run (appended)
    eval/history.csv  one summary row per run, including accuracy per type (appended)
"""

import argparse
import csv
import re
import time
from collections import defaultdict
from contextlib import closing
from datetime import datetime
from pathlib import Path

from groq import APIError

from config import TOP_K
from db import get_db
from llm import LLM_NAME
from rag import answer
from retrieve import expand, rewrite_query, search

RESULTS = Path("eval/results.csv")
HISTORY = Path("eval/history.csv")


def norm(text: str) -> str:
    """Lowercase, unify dashes, drop thousands separators, '₹ 10' == '₹10', collapse spaces."""
    text = re.sub(r"[\u2010-\u2015]", "-", text.lower())
    text = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", text)  # "working-capital" == "working capital"
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    # \b: only the standalone word "Rs"/"Rs." (a bug once turned "Karigars for" into "kariga₹for")
    text = re.sub(r"(₹|\brs\b\.?)\s*", "₹", text)
    return " ".join(text.split())


def split(cell: str) -> list[str]:
    return [x.strip() for x in (cell or "").split(";") if x.strip()]


def evaluate(row: dict) -> dict:
    pages = [int(p) for p in split(row["expected_pages"])]
    terms = split(row["must_contain"])
    t = time.time()
    r = answer(row["question"], doc=row["doc"])
    retrieved = [s["page"] for s in r["sources"]]  # ordered best match first

    if terms == ["NOT_FOUND"]:
        answer_ok, missing = r["not_found"], ([] if r["not_found"] else ["NOT_FOUND"])
    else:
        # A term may list alternatives with "|": any one of them counts.
        missing = [t for t in terms if not any(norm(a) in norm(r["answer"]) for a in t.split("|"))]
        answer_ok = not missing and not r["not_found"]

    rank = next((i for i, p in enumerate(retrieved, 1) if p in pages), None)
    return {
        "id": row["id"], "doc": row["doc"], "type": row["type"], "question": row["question"],
        "retrieval_hit": rank is not None if pages else None,  # None = no page to find
        "hit_rank": rank,
        "answer_ok": answer_ok,
        "cited_right_page": bool(set(r["cited_pages"]) & set(pages)) if pages else None,
        "invalid_citations": len(r["invalid_citations"]),
        "missing_terms": ";".join(missing),
        "retrieved_pages": ";".join(map(str, retrieved)),
        "cited_pages": ";".join(map(str, r["cited_pages"])),
        "unsupported_numbers": ";".join(r["unsupported_numbers"]),
        "unsupported_claims": "not run" if r["unsupported_claims"] is None else " | ".join(r["unsupported_claims"]),
        "tokens": r["tokens"],
        "seconds": round(time.time() - t, 1),
        "answer": r["answer"],
    }


def evaluate_retrieval(row: dict, rewrite: bool, use_reranker: bool) -> dict:
    """Score only the search step: is an expected page among the retrieved passages?"""
    with closing(get_db()) as conn:
        queries = rewrite_query(row["question"])[0] if rewrite else None
        hits = search(row["question"], row["doc"], conn, queries=queries, use_reranker=use_reranker)
        retrieved = [p["page"] for p in expand(hits, conn)]
    pages = [int(p) for p in split(row["expected_pages"])]
    rank = next((i for i, p in enumerate(retrieved, 1) if p in pages), None)
    return {"id": row["id"], "type": row["type"], "retrieval_hit": rank is not None,
            "hit_rank": rank, "retrieved": retrieved}


def compare_retrieval(rows: list[dict], label: str, rewrite: bool, use_reranker: bool) -> None:
    """Print hit rate and mean reciprocal rank for one combination of search settings."""
    results = [evaluate_retrieval(r, rewrite, use_reranker) for r in rows if r["expected_pages"]]
    for r in results:
        if not r["retrieval_hit"]:
            print(f"  missed {r['id']} ({r['type']}): got pages {r['retrieved']}")
    mrr = sum(1 / r["hit_rank"] for r in results if r["hit_rank"]) / len(results)
    print(f"{label}: retrieval {score(results, 'retrieval_hit')}, MRR {mrr:.2f}")


def score(results: list[dict], key: str) -> str:
    scored = [x[key] for x in results if x[key] is not None]
    return f"{sum(scored)}/{len(scored)} ({sum(scored) / len(scored):.0%})" if scored else "-"


def append_csv(path: Path, rows: list[dict]) -> None:
    """Append rows; if the columns changed since the file was created, rewrite it with all columns."""
    old, fields = [], list(rows[0])
    if path.exists():
        with open(path, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            old = list(reader)
            fields = list(reader.fieldnames or []) + [k for k in rows[0] if k not in (reader.fieldnames or [])]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(old + rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="eval/questions.csv")
    ap.add_argument("--label", default="run")
    ap.add_argument("--doc", help="only questions about this document")
    ap.add_argument("--type", help="only questions of this type")
    ap.add_argument("--retrieval-only", action="store_true", help="score search without writing answers")
    ap.add_argument("--rewrite", action="store_true", help="with --retrieval-only: add query rewriting")
    ap.add_argument("--rerank", action="store_true", help="with --retrieval-only: add reranking")
    args = ap.parse_args()

    with open(args.csv, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["must_contain"].strip()]
    rows = [r for r in rows if (not args.doc or r["doc"] == args.doc)
            and (not args.type or r["type"] == args.type)]
    if not rows:
        print("No questions to run.")
        return

    if args.retrieval_only:
        compare_retrieval(rows, args.label, args.rewrite, args.rerank)
        return

    print(f"Model: {LLM_NAME} | top_k: {TOP_K} | {len(rows)} questions "
          f"over {len({r['doc'] for r in rows})} documents\n")
    results = []
    for row in rows:
        try:
            res = evaluate(row)
        except APIError as e:
            print(f"Stopped at {row['id']}: {e}")
            break
        results.append(res)
        ret = {True: f"✅ page #{res['hit_rank']}", False: "❌ page missed", None: "– no page"}
        print(f"{res['id']:<7} {res['type']:<9} {ret[res['retrieval_hit']]:<14} "
              f"{'✅' if res['answer_ok'] else '❌'} {res['seconds']:>5}s  {res['question']}")
        if not res["answer_ok"]:
            print(f"        missing: {res['missing_terms'] or '(said not found)'} | "
                  f"retrieved p.{res['retrieved_pages']}\n        got: {res['answer'][:180]!r}")

    if not results:
        return

    # ---- per-type breakdown: where does the system fail most? ----
    by_type = defaultdict(list)
    for r in results:
        by_type[r["type"]].append(r)
    print(f"\n{'type':<10} {'n':>3}  {'answer correct':<16} {'retrieval hit':<16}")
    for typ, rs in sorted(by_type.items(), key=lambda kv: sum(x["answer_ok"] for x in kv[1]) / len(kv[1])):
        print(f"{typ:<10} {len(rs):>3}  {score(rs, 'answer_ok'):<16} {score(rs, 'retrieval_hit'):<16}")

    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    summary = {
        "time": now, "label": args.label, "model": LLM_NAME, "top_k": TOP_K,
        "questions": len(results),
        "retrieval_hit@k": score(results, "retrieval_hit"),
        "answer_correct": score(results, "answer_ok"),
        "cited_right_page": score(results, "cited_right_page"),
        "invalid_citations": sum(r["invalid_citations"] for r in results),
        "flagged_numbers": sum(bool(r["unsupported_numbers"]) for r in results),
        "flagged_claims": sum(r["unsupported_claims"] not in ("", "not run") for r in results),
        "avg_tokens": round(sum(r["tokens"] for r in results) / len(results)),
        "avg_seconds": round(sum(r["seconds"] for r in results) / len(results), 1),
        **{f"acc_{t}": score(rs, "answer_ok") for t, rs in sorted(by_type.items())},
    }
    print("\n" + "\n".join(f"{k:>18}: {v}" for k, v in summary.items()))

    append_csv(RESULTS, [{"time": now, "label": args.label, "model": LLM_NAME, "top_k": TOP_K, **r}
                         for r in results])
    append_csv(HISTORY, [summary])
    print(f"\nAppended {len(results)} rows to {RESULTS} and 1 summary row to {HISTORY}")


if __name__ == "__main__":
    main()
