"""Build a cited research summary of a DRHP: overview sections, financial trends and red flags.

Usage:
    python analysis.py nlc_dhrp.pdf    # analyse, save, and write a PDF report to data/reports/
"""

import logging
import re
import sqlite3
import sys
from contextlib import closing
from datetime import datetime
from typing import NamedTuple

from groq import BadRequestError
from pydantic import BaseModel, ValidationError

from checks import numbers_in
from config import ANALYSIS_REPLY_TOKENS
from db import get_db
from llm import chat
from rag import build_context
from retrieve import expand, search

log = logging.getLogger(__name__)

CHUNKS_PER_QUERY = 2


# ---------- output structure ----------

class Point(BaseModel):
    text: str
    page: int


class Points(BaseModel):
    points: list[Point]


class Metric(BaseModel):
    name: str
    unit: str
    page: int
    values: dict[str, str]  # "Fiscal 2026" -> "13,419.49", as printed


class Financials(BaseModel):
    metrics: list[Metric]


class Flag(BaseModel):
    title: str
    evidence: str
    significance: str
    page: int


class Flags(BaseModel):
    flags: list[Flag]


class SummaryChoice(BaseModel):
    """What the LLM returns: the numbers of the notes it picked."""
    strengths: list[int]
    concerns: list[int]
    questions: list[str]


class Summary(BaseModel):
    strengths: list[Point]
    concerns: list[Point]
    questions: list[str]


class Analysis(BaseModel):
    doc: str
    created: str
    sections: dict[str, list[Point]]  # title -> points
    metrics: list[Metric]
    trends: list[str]                 # calculated in Python
    flags: list[Flag]
    summary: Summary
    dropped: int                      # statements removed by the source check
    tokens: int


# ---------- what to look for ----------

class Topic(NamedTuple):
    sections: tuple[str, ...]  # DRHP sections to search
    queries: list[str]
    instructions: str = ""


SECTIONS = {
    "Business overview": Topic(
        ("OUR BUSINESS",),
        ["we are engaged in the business of", "overview of our company", "revenue by product or segment",
         "our competitive strengths"],
        "Describe what the company does, its main products or segments and its stated strengths."),
    "IPO structure": Topic(
        ("THE OFFER", "OBJECTS OF THE OFFER"),
        ["offer size fresh issue offer for sale", "offer for sale selling shareholders",
         "net proceeds are proposed to be utilised in accordance with the table"],
        "Give the fresh issue size, the offer for sale and its sellers, and how the proceeds will be used."),
    "Promoters and management": Topic(
        ("OUR PROMOTERS AND PROMOTER GROUP", "CAPITAL STRUCTURE", "OUR MANAGEMENT"),
        ["the promoters of our company are", "pre-offer shareholding of our promoters percentage",
         "board of directors chairman managing director"],
        "Name the promoters, their shareholding before the offer and the key managers."),
    "Major risks": Topic(
        ("RISK FACTORS",),
        ["our business is dependent on", "loss of customers or suppliers may adversely affect us",
         "outstanding litigation and regulatory approvals", "working capital and indebtedness"],
        "List the most important risks specific to this company, not general market risks."),
    "Valuation information": Topic(
        ("BASIS FOR OFFER PRICE", "BASIS FOR THE OFFER PRICE"),
        ["basic and diluted earnings per share", "comparison with listed industry peers P/E ratio",
         "return on net worth and net asset value per equity share"],
        "Report EPS, return on net worth, net asset value and peer comparison as disclosed. "
        "[●] means not yet decided: say so. Do not judge whether the offer is cheap or expensive."),
}

FINANCIALS = Topic(
    ("SUMMARY OF RESTATED", "BASIS FOR OFFER PRICE", "BASIS FOR THE OFFER PRICE",
     "MANAGEMENT’S DISCUSSION AND ANALYSIS"),
    ["key performance indicators revenue EBITDA profit after tax total borrowings",
     "restated statement of profit and loss revenue from operations profit for the year",
     "net cash generated from operating activities"])

RED_FLAGS = Topic(
    ("RISK FACTORS", "OUTSTANDING LITIGATION", "SUMMARY OF CONTINGENT LIABILITIES"),
    ["revenue from top 10 customers percentage", "dependence on limited number of suppliers percentage",
     "outstanding litigation against our company amount involved", "related party transactions",
     "negative cash flows from operating activities", "contingent liabilities"])


# ---------- prompts ----------

RULES = """You analyse an Indian IPO prospectus (DRHP) for a researcher.
Use ONLY the CONTEXT. Copy figures and names exactly as printed, with their unit and period.
"page" is the number in the "=== page X | section ===" header above the passage you used.
Ignore page numbers printed inside the text.
Leave out anything the CONTEXT does not state. Do not give investment advice."""

POINTS_FORMAT = """
Write 3 to 6 short points, one fact each.
Reply as JSON: {"points": [{"text": "...", "page": 1}]}"""

FINANCIALS_PROMPT = RULES + """
Extract the company's own full-year figures for each fiscal year shown. Use the restated figures,
not proforma ones, and never those of a peer company. Skip half-year periods.
Metric names to use: Revenue from operations, EBITDA, Profit after tax, Total borrowings, Net worth,
Operating cash flow. Leave out a metric you cannot find. Keep brackets on negative figures.
Reply as JSON: {"metrics": [{"name": "...", "unit": "₹ million", "page": 1,
"values": {"Fiscal 2026": "1,234.56", "Fiscal 2025": "(12.30)"}}]}"""

FLAGS_PROMPT = RULES + """
List facts about this company that a careful investor should look into: customer or supplier
concentration, litigation, related-party transactions, contingent liabilities, promoter concerns.
A disclosed risk is not proof of a problem: report only specific facts or figures, and explain in one
neutral sentence why each may matter. Skip anything reported as nil or absent.
Reply as JSON: {"flags": [{"title": "...", "evidence": "...", "significance": "...", "page": 1}]}"""

SUMMARY_PROMPT = """You summarise research notes on an IPO prospectus.
Each note starts with its number. Pick the notes that matter most to an investor: 3 to 5 strengths and
3 to 5 concerns, most important first. Skip neutral facts and do not pick two notes on the same fact.
Then write 3 to 5 questions the notes leave unanswered, without figures.
Stay neutral. Do not recommend subscribing or avoiding.
Reply as JSON: {"strengths": [1, 2], "concerns": [3, 4], "questions": ["..."]}"""


# ---------- LLM steps ----------

def gather(topic: Topic, doc: str, conn: sqlite3.Connection) -> list[dict]:
    """Collect the best passages for each query of a topic."""
    chunks = {}
    for query in topic.queries:
        for chunk in search(query, doc, conn, k=CHUNKS_PER_QUERY, sections=topic.sections):
            chunks[chunk["id"]] = chunk
    return expand(list(chunks.values()), conn)


_finished: dict = {}  # replies of an unfinished analysis, so that trying again does not pay for them twice


def ask_json(system: str, content: str, schema: type[BaseModel]) -> tuple[BaseModel, int]:
    """Ask for JSON and validate it against a schema. If JSON mode fails, the second try
    asks for plain text and reads the JSON out of it."""
    key = (system, content)
    if key in _finished:
        return _finished[key]
    messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
    for json_mode in (True, False):
        try:
            reply = chat(messages, json_mode=json_mode, max_tokens=ANALYSIS_REPLY_TOKENS)
            text = reply.text[reply.text.find("{"):reply.text.rfind("}") + 1]
            _finished[key] = schema.model_validate_json(text), reply.tokens
            return _finished[key]
        except (ValidationError, BadRequestError) as e:
            if not json_mode:
                raise
            log.warning("Invalid JSON for %s, retrying without JSON mode: %s", schema.__name__, e)


def find_page(text: str, cited: int, passages: list[dict]) -> int | None:
    """Return the page that holds every figure in the text: the cited page if it does, otherwise
    another retrieved page. Without figures, only the cited page counts. None if there is no such page."""
    figures = numbers_in(text)
    pages = {p["page"]: numbers_in(p["text"]) for p in passages}
    if cited in pages and figures <= pages[cited]:
        return cited
    return next((page for page, found in pages.items() if figures and figures <= found), None)


LOSS = re.compile(r"\bloss(?:es)? of\s*(?:₹|rs\.?)?\s*(\d[\d,]*(?:\.\d+)?)", re.I)


def misread_loss(text: str, source: str) -> bool:
    """True if the text calls a figure a loss, but the source neither prints it in brackets nor calls it one."""
    losses = LOSS.findall(source)
    return any(f"({figure})" not in source and figure not in losses for figure in LOSS.findall(text))


def keep_supported(items: list, get_text, passages: list[dict]) -> list:
    """Keep the items whose text is supported by a retrieved page, correcting the page if needed."""
    kept = []
    for item in items:
        page = find_page(get_text(item), item.page, passages)
        source = next((p["text"] for p in passages if p["page"] == page), "")
        if page is None or misread_loss(get_text(item), source):
            log.warning("Dropped (page %s): %s", item.page, get_text(item))
        else:
            kept.append(item.model_copy(update={"page": page}))
    return kept


# ---------- calculations ----------

def to_number(value: str) -> float | None:
    """Convert a printed figure to a number: "(1,234.5)" -> -1234.5."""
    match = re.search(r"\d+(?:\.\d+)?", value.replace(",", ""))
    if not match:
        return None
    negative = value.strip().startswith(("(", "-", "−"))
    return -float(match.group()) if negative else float(match.group())


def yearly(metric: Metric) -> list[tuple[int, float]]:
    """Return [(year, value), ...], oldest first."""
    rows = []
    for period, printed in metric.values.items():
        year, value = re.search(r"20\d\d", period), to_number(printed)
        if year and value is not None:
            rows.append((int(year.group()), value))
    return sorted(rows)


def change(old: float, new: float) -> float | None:
    """Percentage change, or None when the starting value is not positive."""
    return (new - old) / old * 100 if old > 0 else None


def calculate_trends(metrics: list[Metric]) -> list[str]:
    """Year-on-year growth for each metric, and margins on revenue."""
    trends = []
    data = {m.name: yearly(m) for m in metrics}
    for name, rows in data.items():
        if name == "Operating cash flow":
            continue
        for (y1, v1), (y2, v2) in zip(rows, rows[1:]):
            growth = change(v1, v2)
            if growth is not None:
                trends.append(f"{name}: {growth:+.1f}% in Fiscal {y2} over Fiscal {y1}")
    revenue = dict(data.get("Revenue from operations", []))
    for name in ("EBITDA", "Profit after tax"):
        margins = [f"{value / revenue[year] * 100:.1f}% (Fiscal {year})"
                   for year, value in data.get(name, []) if revenue.get(year)]
        if margins:
            trends.append(f"{name} as a share of revenue: " + ", ".join(margins))
    return trends


def calculate_flags(metrics: list[Metric]) -> list[Flag]:
    """Red flags that follow from the figures alone."""
    flags = []
    for m in metrics:
        rows = yearly(m)
        if not rows:
            continue
        year, latest = rows[-1]
        printed = "; ".join(f"{period}: {value}" for period, value in m.values.items())
        evidence = f"{m.name} ({m.unit}): {printed}"

        if m.name == "Operating cash flow":
            negative = [str(y) for y, v in rows if v < 0]
            if negative:
                flags.append(Flag(
                    title=f"Negative operating cash flow in Fiscal {', '.join(negative)}", evidence=evidence, page=m.page,
                    significance="The business used cash in its operations and needed other funding in those years."))
        elif len(rows) > 1:
            growth = change(rows[-2][1], latest)
            if m.name in ("Revenue from operations", "EBITDA", "Profit after tax") and latest < rows[-2][1]:
                flags.append(Flag(
                    title=f"{m.name} fell in Fiscal {year}", evidence=evidence, page=m.page,
                    significance="A decline just before an IPO is worth understanding: check whether it is a one-off."))
            if m.name == "Total borrowings" and growth is not None and growth > 25:
                flags.append(Flag(
                    title=f"Borrowings rose {growth:.0f}% in Fiscal {year}", evidence=evidence, page=m.page,
                    significance="Higher debt raises interest costs and repayment pressure."))
    return flags


# ---------- workflow ----------

def analyse(doc: str, conn: sqlite3.Connection, progress=None) -> Analysis:
    """Run every step for one document and save the result."""
    steps, done, tokens, dropped = len(SECTIONS) + 3, 0, 0, 0

    def report(name: str) -> None:
        nonlocal done
        done += 1
        if progress:
            progress(done, steps, name)

    sections = {}
    for title, topic in SECTIONS.items():
        report(title)
        passages = gather(topic, doc, conn)
        reply, used = ask_json(f"{RULES}\n{topic.instructions}{POINTS_FORMAT}",
                               f"CONTEXT:\n{build_context(passages)}", Points)
        sections[title] = keep_supported(reply.points, lambda p: p.text, passages)
        dropped += len(reply.points) - len(sections[title])
        tokens += used

    report("Financial trends")
    passages = gather(FINANCIALS, doc, conn)
    reply, used = ask_json(FINANCIALS_PROMPT, f"CONTEXT:\n{build_context(passages)}", Financials)
    metrics = keep_supported(reply.metrics, lambda m: " ".join(m.values.values()), passages)
    dropped += len(reply.metrics) - len(metrics)
    for m in metrics:  # some companies call it "Operating EBITDA"
        m.name = "EBITDA" if m.name == "Operating EBITDA" else m.name
    tokens += used

    report("Red flags")
    passages = gather(RED_FLAGS, doc, conn)
    reply, used = ask_json(FLAGS_PROMPT, f"CONTEXT:\n{build_context(passages)}", Flags)
    disclosed = keep_supported(reply.flags, lambda f: f.evidence, passages)
    dropped += len(reply.flags) - len(disclosed)
    flags = calculate_flags(metrics) + disclosed
    tokens += used

    report("Summary")
    notes = [p for points in sections.values() for p in points]
    notes += [Point(text=f"{f.title}: {f.evidence}", page=f.page) for f in flags]
    notes += [Point(text=trend, page=m.page) for m in metrics for trend in calculate_trends([m])]
    choice, used = ask_json(SUMMARY_PROMPT, "NOTES:\n" + "\n".join(
        f"{i}. {note.text}" for i, note in enumerate(notes, 1)), SummaryChoice)
    tokens += used
    summary = Summary(
        strengths=[notes[i - 1] for i in choice.strengths if 0 < i <= len(notes)],
        concerns=[notes[i - 1] for i in choice.concerns if 0 < i <= len(notes)],
        questions=choice.questions)

    result = Analysis(
        doc=doc, created=datetime.now().strftime("%Y-%m-%d %H:%M"), sections=sections, metrics=metrics,
        trends=calculate_trends(metrics), flags=flags, summary=summary, dropped=dropped, tokens=tokens)
    with conn:
        conn.execute("INSERT OR REPLACE INTO analyses VALUES (?, ?, ?)",
                     (doc, result.created, result.model_dump_json()))
    _finished.clear()  # "Run again" should ask the model again
    return result


def load_analysis(doc: str, conn: sqlite3.Connection) -> Analysis | None:
    """Return the saved analysis of a document, if there is one."""
    row = conn.execute("SELECT result FROM analyses WHERE doc = ?", (doc,)).fetchone()
    return Analysis.model_validate_json(row[0]) if row else None


if __name__ == "__main__":
    from report import save_report

    document = sys.argv[1]
    with closing(get_db()) as connection:
        analysis = analyse(document, connection, lambda d, t, name: print(f"{d}/{t} {name}", flush=True))
    print(f"{analysis.dropped} statements dropped, {analysis.tokens} tokens")
    print("Report:", save_report(analysis))
