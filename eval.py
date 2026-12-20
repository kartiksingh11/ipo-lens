"""Evaluate IPO Lens against hand-written questions and answers.

Usage:
    python eval.py                        # runs eval/questions.csv, label "run"
    python eval.py --label baseline       # name the run (shows up in eval/history.csv)
    python eval.py --csv other.csv --doc nlc_dhrp.pdf

questions.csv columns (fill in by hand, from reading the PDF yourself):
    expected_pages   PDF page numbers that contain the answer, separated by ";"  e.g. 110 or 6;261
                     (the page number in the PDF viewer, not the number printed on the page)
                     leave empty if the answer is not in the document
    expected_answer  the answer in your own words (for people reading the results)
    must_contain     key terms a correct answer MUST include, separated by ";"
                     e.g. borrowings;general corporate purposes
                     use | for acceptable alternatives, e.g. 7297.81|1726.41
                     write NOT_FOUND if the document does not contain the answer
"""

import argparse
import csv
import re
import time
from datetime import datetime
from pathlib import Path

from rag import LLM_NAME, TOP_K, answer

HISTORY = Path("eval/history.csv")


def norm(text: str) -> str:
    """Lowercase, unify dashes, drop thousands separators, '₹ 10' == '₹10', collapse spaces."""
    text = re.sub(r"[\u2010-\u2015]", "-", text.lower())
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = re.sub(r"(₹|rs\.?)\s*", "₹", text)
    return " ".join(text.split())


def split(cell: str) -> list[str]:
    return [x.strip() for x in (cell or "").split(";") if x.strip()]


def evaluate(row: dict, doc: str | None) -> dict:
    pages = [int(p) for p in split(row["expected_pages"])]
    terms = split(row["must_contain"])
    t = time.time()
    r = answer(row["question"], doc=doc)
    retrieved = [s["page"] for s in r["sources"]]  # ordered best match first

    if terms == ["NOT_FOUND"]:
        answer_ok, missing = r["not_found"], ([] if r["not_found"] else ["NOT_FOUND"])
    else:
        # A term may list alternatives with "|": any one of them counts.
        missing = [t for t in terms if not any(norm(a) in norm(r["answer"]) for a in t.split("|"))]
        answer_ok = not missing and not r["not_found"]

    rank = next((i for i, p in enumerate(retrieved, 1) if p in pages), None)
    return {
        "id": row["id"], "question": row["question"],
        "retrieval_hit": rank is not None if pages else None,  # None = no page to find
        "hit_rank": rank,
        "answer_ok": answer_ok,
        "cited_right_page": bool(set(r["cited_pages"]) & set(pages)) if pages else None,
        "invalid_citations": len(r["invalid_citations"]),
        "missing_terms": ";".join(missing),
        "retrieved_pages": ";".join(map(str, retrieved)),
        "cited_pages": ";".join(map(str, r["cited_pages"])),
        "seconds": round(time.time() - t, 1),
        "answer": r["answer"],
    }


def pct(results: list[dict], key: str) -> str:
    scored = [x[key] for x in results if x[key] is not None]
    return f"{sum(scored)}/{len(scored)}" + (f" ({sum(scored) / len(scored):.0%})" if scored else "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="eval/questions.csv")
    ap.add_argument("--label", default="run")
    ap.add_argument("--doc", default="nlc_dhrp.pdf")
    args = ap.parse_args()

    with open(args.csv, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    ready = [r for r in rows if r["must_contain"].strip()]
    if len(ready) < len(rows):
        print(f"Skipping {len(rows) - len(ready)} question(s) with no must_contain filled in.")
    if not ready:
        return

    print(f"Model: {LLM_NAME} | top_k: {TOP_K} | doc: {args.doc} | {len(ready)} questions\n")
    results = []
    for row in ready:
        res = evaluate(row, args.doc)
        results.append(res)
        ret = {True: f"✅ page at #{res['hit_rank']}", False: "❌ page missed", None: "– no page"}
        print(f"Q{res['id']:>2} {ret[res['retrieval_hit']]:<16} "
              f"{'✅ answer' if res['answer_ok'] else '❌ answer'}  {res['seconds']:>5}s  "
              f"{res['question']}")
        if not res["answer_ok"]:
            print(f"     missing: {res['missing_terms'] or '(said not found)'} | "
                  f"retrieved p.{res['retrieved_pages']}\n     got: {res['answer'][:200]!r}")

    summary = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M"), "label": args.label,
        "model": LLM_NAME, "top_k": TOP_K, "questions": len(results),
        "retrieval_hit@k": pct(results, "retrieval_hit"),
        "answer_correct": pct(results, "answer_ok"),
        "cited_right_page": pct(results, "cited_right_page"),
        "invalid_citations": sum(r["invalid_citations"] for r in results),
        "avg_seconds": round(sum(r["seconds"] for r in results) / len(results), 1),
    }
    print("\n" + "\n".join(f"{k:>18}: {v}" for k, v in summary.items()))

    # Per-question detail for this run, plus one summary line per run for comparison.
    runs = Path("eval/runs"); runs.mkdir(parents=True, exist_ok=True)
    detail = runs / f"{datetime.now():%Y%m%d-%H%M}_{args.label}.csv"
    with open(detail, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0])); w.writeheader(); w.writerows(results)
    new = not HISTORY.exists()
    with open(HISTORY, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary))
        if new:
            w.writeheader()
        w.writerow(summary)
    print(f"\nSaved {detail} and appended to {HISTORY}")


if __name__ == "__main__":
    main()
