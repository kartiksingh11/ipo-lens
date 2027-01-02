from contextlib import closing

import fitz
import httpx
import pytest
from groq import BadRequestError

import analysis
from analysis import Analysis, Financials, Flag, Flags, Metric, Point, Points, Summary, SummaryChoice
from db import get_db
from llm import Reply
from report import save_report


def metric(name, page=1, **years):
    return Metric(name=name, unit="₹ million", page=page,
                  values={year.replace("FY", "Fiscal "): value for year, value in years.items()})


@pytest.mark.parametrize("printed, number", [
    ("13,419.49", 13419.49), ("(4,209.66)", -4209.66), ("-5.52", -5.52), ("Nil", None)])
def test_to_number(printed, number):
    assert analysis.to_number(printed) == number


def test_growth_and_margin():
    trends = analysis.calculate_trends([
        metric("Revenue from operations", FY2026="200.00", FY2025="100.00"),
        metric("Profit after tax", FY2026="30.00", FY2025="10.00")])
    assert "Revenue from operations: +100.0% in Fiscal 2026 over Fiscal 2025" in trends
    assert "Profit after tax as a share of revenue: 10.0% (Fiscal 2025), 15.0% (Fiscal 2026)" in trends


def test_growth_is_skipped_when_the_base_is_a_loss():
    assert analysis.change(-5, 10) is None


def test_flags_from_figures():
    titles = [f.title for f in analysis.calculate_flags([
        metric("Profit after tax", FY2026="80.00", FY2025="100.00"),
        metric("Total borrowings", FY2026="150.00", FY2025="100.00"),
        metric("Operating cash flow", FY2026="(20.00)", FY2025="10.00")])]
    assert titles == ["Profit after tax fell in Fiscal 2026", "Borrowings rose 50% in Fiscal 2026",
                      "Negative operating cash flow in Fiscal 2026"]


def test_healthy_figures_raise_no_flags():
    assert analysis.calculate_flags([metric("Total borrowings", FY2026="110.00", FY2025="100.00")]) == []


def test_cash_flow_has_no_growth_rate():
    assert analysis.calculate_trends([metric("Operating cash flow", FY2026="(71.30)", FY2025="1.39")]) == []


def test_find_page():
    passages = [{"page": 5, "text": "Revenue was 13,419.49"}, {"page": 6, "text": "Profit was 934.22"}]
    assert analysis.find_page("Revenue of ₹13,419.49 million", 5, passages) == 5
    assert analysis.find_page("Profit of 934.22", 5, passages) == 6       # page is corrected
    assert analysis.find_page("Profit of 999.99", 6, passages) is None    # figure is not in the source
    assert analysis.find_page("No figures", 99, passages) is None         # page was not retrieved


def test_profit_reported_as_a_loss_is_dropped():
    passages = [{"page": 51, "text": "Restated profit/(loss) after tax 1,516.08 (25.65)"}]
    points = [Point(text="A loss of ₹1,516.08 million", page=51), Point(text="A loss of ₹25.65 million", page=51)]
    assert [p.text for p in analysis.keep_supported(points, lambda p: p.text, passages)] == ["A loss of ₹25.65 million"]


def test_ask_json_retries_without_json_mode_and_keeps_the_reply(monkeypatch):
    modes = []

    def chat(messages, json_mode, max_tokens):
        modes.append(json_mode)
        if json_mode:
            response = httpx.Response(400, request=httpx.Request("POST", "http://groq.test"))
            raise BadRequestError("json_validate_failed", response=response, body=None)
        return Reply('Here it is: {"points": [{"text": "Sold 500 units", "page": 1}]}', 7)

    monkeypatch.setattr(analysis, "chat", chat)
    monkeypatch.setattr(analysis, "_finished", {})
    first = analysis.ask_json("system", "content", Points)
    assert first[0].points[0].text == "Sold 500 units"
    assert analysis.ask_json("system", "content", Points) == first
    assert modes == [True, False]  # the second call was answered from memory


def test_analyse_checks_sources_and_reuses_checked_text(tmp_path, monkeypatch):
    replies = {
        "Points": Points(points=[Point(text="Sold 500 units", page=1), Point(text="Sold 999 units", page=1)]),
        "Financials": Financials(metrics=[metric("Profit after tax", FY2026="80.00", FY2025="100.00")]),
        "Flags": Flags(flags=[]),
        "SummaryChoice": SummaryChoice(strengths=[1, 99], concerns=[6], questions=["Why?"]),
    }
    monkeypatch.setattr(analysis, "gather", lambda *a: [
        {"page": 1, "section": "OUR BUSINESS", "text": "500 units, profit 80.00 and 100.00"}])
    monkeypatch.setattr(analysis, "ask_json", lambda system, content, schema: (replies[schema.__name__], 10))
    with closing(get_db(tmp_path / "t.db")) as conn:
        result = analysis.analyse("a.pdf", conn)
        assert analysis.load_analysis("a.pdf", conn) == result
    assert [p.text for p in result.sections["Major risks"]] == ["Sold 500 units"]
    assert result.dropped == 5
    assert [p.text for p in result.summary.strengths] == ["Sold 500 units"]
    assert result.summary.concerns[0].text.startswith("Profit after tax fell in Fiscal 2026")


def test_report_contains_every_part(tmp_path, monkeypatch):
    monkeypatch.setattr("report.REPORT_DIR", tmp_path)
    point = Point(text="Makes <gold> jewellery worth ₹5", page=7)
    path = save_report(Analysis(
        doc="a.pdf", created="2026-01-01", sections={"Business overview": [point]},
        metrics=[metric("EBITDA", FY2026="12.50")], trends=["EBITDA: up"],
        flags=[Flag(title="Litigation", evidence="Two cases", significance="Cost", page=8)],
        summary=Summary(strengths=[point], concerns=[], questions=["What is the price?"]), dropped=0, tokens=1))
    with fitz.open(path) as pdf:
        text = " ".join(" ".join(page.get_text() for page in pdf).split())
    for expected in ("<gold> jewellery worth ₹5 (page 7)", "12.50", "Litigation", "What is the price?", "Not investment advice"):
        assert expected in text
