import checks
from llm import Reply


def test_cited_pages_formats():
    assert checks.cited_pages("Up (page 6) and (pages 12, 14 and 261)") == [6, 12, 14, 261]


def test_bracket_citations_are_read_and_not_treated_as_figures():
    answer = "Peak power supply 【174】 and FDRE 【176†L1-L5】 and RTC 【160, 161】"
    assert checks.cited_pages(answer) == [160, 161, 174, 176]
    assert checks.unsupported_numbers(answer, "no figures here") == []


def test_numbers_ignore_commas_citations_and_list_markers():
    answer = "1. Revenue was ₹13,419.49 million (page 99)"
    assert checks.unsupported_numbers(answer, "Revenue | 13419.49") == []


def test_wrong_number_is_flagged():
    assert checks.unsupported_numbers("Profit was 934.99 (page 5)", "Profit 934.22") == ["934.99"]


def test_claim_check_reads_model_reply(monkeypatch):
    monkeypatch.setattr(checks, "chat", lambda *a, **k: Reply('{"unsupported": ["x"]}', 10))
    assert checks.unsupported_claims("x", "y") == (["x"], 10)


def test_claim_check_reports_when_it_could_not_run(monkeypatch):
    monkeypatch.setattr(checks, "chat", lambda *a, **k: Reply("not json", 10))
    assert checks.unsupported_claims("x", "y") == (None, 0)
