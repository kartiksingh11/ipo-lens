from ingest import find_section, split_rows, split_text, tidy_table


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"word{i}" for i in range(1000))
    chunks = split_text(text, size=800, overlap=150)
    assert all(len(c) <= 800 for c in chunks)
    assert all(a.split()[-1] in b for a, b in zip(chunks, chunks[1:]))


def test_section_heading_updates_and_persists():
    assert find_section("SECTION II – RISK FACTORS\nSome text", "COVER") == "RISK FACTORS"
    assert find_section("ordinary paragraph", "RISK FACTORS") == "RISK FACTORS"


def test_split_header_cells_are_merged():
    raw = [["Particulars", "", "Fiscal 2026", "", "Fiscal 2025"],
           [None, None, "(Consolidated)", None, "(Standalone)"],
           ["Revenue", "22,115.37", None, "18,832.99", None]]
    header, rows = tidy_table(raw)
    assert header == ["Particulars", "Fiscal 2026 (Consolidated)", "Fiscal 2025 (Standalone)"]
    assert rows == [["Revenue", "22,115.37", "18,832.99"]]


def test_label_cell_spanning_columns_stays_a_label():
    raw = [["Particulars", None, "", "2026"], ["I", "Revenue", "13,419.49", None]]
    assert tidy_table(raw)[1] == [["I Revenue", "13,419.49"]]


def test_long_table_is_split_without_losing_rows():
    rows = [[f"row {i}", "1,000.00"] for i in range(100)]
    parts = split_rows(["Item", "Amount"], rows, limit=500)
    assert len(parts) > 1
    assert [row for part in parts for row in part] == rows
