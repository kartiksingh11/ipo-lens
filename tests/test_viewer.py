import fitz

import viewer


def test_figures_and_phrases_are_found_but_not_single_words():
    words = "Repayment of certain outstanding borrowings ₹24,750.00 million on page 110 certain".split()
    answer = "Repayment of certain outstanding debt: ₹ 24,750.00 (page 110)"
    assert viewer.supporting_words(answer, words) == {0, 1, 2, 3, 5}


def test_page_image_is_highlighted(tmp_path, monkeypatch):
    with fitz.open() as pdf:
        pdf.new_page().insert_text((72, 72), "Fresh issue of 33,000.00 million")
        pdf.save(tmp_path / "a.pdf")
    monkeypatch.setattr(viewer, "PDF_DIRS", (tmp_path,))
    with_match = viewer.page_image("a.pdf", 1, "It is 33,000.00 (page 1)")
    assert with_match.startswith(b"\x89PNG") and with_match != viewer.page_image("a.pdf", 1, "Nothing")
    assert viewer.page_image("a.pdf", 9, "x") is None
    assert viewer.page_image("missing.pdf", 1, "x") is None
