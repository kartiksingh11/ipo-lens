"""Read a DRHP PDF and save its text, tables and images as searchable chunks.

Usage:
    python ingest.py nlc_dhrp.pdf            # text and tables
    python ingest.py nlc_dhrp.pdf --images   # charts and scanned pages (resumable, needs a Groq key)
"""

import argparse
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF
from groq import APIError

from config import CHUNK_OVERLAP, CHUNK_SIZE, GROQ_API_KEY, MAX_TABLE_CHARS, MIN_CHUNK
from db import get_db, insert_chunks
from llm import describe_picture

MIN_IMAGE_AREA = 0.04  # share of the page; smaller images are treated as logos
IMAGE_DPI = 110

# A figure such as 13,419.49 or 74.37, but not a year such as 2026.
AMOUNT = re.compile(r"\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+\.\d+")

# Headings that every DRHP uses, in document order.
SECTIONS = (
    "DEFINITIONS AND ABBREVIATIONS", "FORWARD-LOOKING STATEMENTS", "SUMMARY OF THE OFFER DOCUMENT",
    "RISK FACTORS", "THE OFFER", "SUMMARY OF FINANCIAL INFORMATION", "SUMMARY FINANCIAL INFORMATION",
    "SUMMARY OF RESTATED", "SUMMARY OF CONTINGENT LIABILITIES", "SUMMARY OF RELATED PARTY TRANSACTIONS",
    "GENERAL INFORMATION", "CAPITAL STRUCTURE", "OBJECTS OF THE OFFER", "BASIS FOR OFFER PRICE",
    "BASIS FOR THE OFFER PRICE", "STATEMENT OF POSSIBLE SPECIAL TAX BENEFITS", "INDUSTRY OVERVIEW",
    "OUR BUSINESS", "KEY REGULATIONS AND POLICIES", "HISTORY AND CERTAIN CORPORATE MATTERS",
    "OUR MANAGEMENT", "OUR PROMOTERS AND PROMOTER GROUP", "OUR GROUP COMPANIES", "GROUP COMPANIES",
    "DIVIDEND POLICY", "FINANCIAL INFORMATION", "OTHER FINANCIAL INFORMATION", "CAPITALISATION STATEMENT",
    "FINANCIAL INDEBTEDNESS", "MANAGEMENT’S DISCUSSION AND ANALYSIS", "OUTSTANDING LITIGATION",
    "GOVERNMENT AND OTHER APPROVALS", "OTHER REGULATORY AND STATUTORY DISCLOSURES", "TERMS OF THE OFFER",
    "OFFER STRUCTURE", "OFFER PROCEDURE", "RESTRICTIONS ON FOREIGN OWNERSHIP", "MATERIAL CONTRACTS",
    "DECLARATION",
)


# ---------- page classification ----------

@dataclass
class PageInfo:
    has_tables: bool
    is_scanned: bool
    images: list[fitz.Rect]  # large images, or the whole page if it is scanned


def classify_page(page: fitz.Page, text: str) -> PageInfo:
    """Decide which extractors a page needs."""
    is_scanned = len(text) < MIN_CHUNK
    if is_scanned:
        images = [page.rect]
    else:
        rects = [fitz.Rect(img["bbox"]) & page.rect for img in page.get_image_info()]
        images = [r for r in rects if r.get_area() / page.rect.get_area() >= MIN_IMAGE_AREA]
    return PageInfo(len(AMOUNT.findall(text)) >= 4, is_scanned, images)


def find_section(text: str, current: str) -> str:
    """Return the standard heading at the top of the page, or keep the current section."""
    for line in text.splitlines()[:5]:
        heading = re.sub(r"^SECTION\s*[–-]?\s*[IVX]+\s*[:–-]?\s*", "", line.strip())
        for name in SECTIONS:
            if heading.isupper() and heading.startswith(name):
                current = name
    return current


# ---------- text ----------

def clean(text: str) -> str:
    """Collapse runs of spaces in each line and drop blank lines."""
    lines = (" ".join(line.split()) for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into chunks of about `size` characters that share `overlap` characters,
    cutting at a line, sentence or word break."""
    chunks, start = [], 0
    while start < len(text):
        end = start + size
        if end < len(text):
            # Look for the best break point in the last 40% of the window.
            window_start = start + int(size * 0.6)
            window = text[window_start:end]
            for sep in ("\n", ". ", " "):
                cut = window.rfind(sep)
                if cut != -1:
                    end = window_start + cut + len(sep)
                    break
        chunk = text[start:end].strip()
        if len(chunk) >= MIN_CHUNK:
            chunks.append(chunk)
        if end >= len(text):
            break
        # Step back by `overlap`, then forward to the next word.
        next_start = end - overlap
        space = text.find(" ", next_start, end)
        start = max(space + 1 if space != -1 else next_start, start + 1)
    return chunks


def extract_text(page: fitz.Page) -> str:
    return clean(page.get_text("text"))


def caption_above(page: fitz.Page, top: float) -> str:
    """Return the lines just above a table or image, which usually name it."""
    # Each word is (x0, y0, x1, y1, text, ...).
    words = [w[4] for w in page.get_text("words") if w[1] >= top - 60 and w[3] <= top + 2]
    return " ".join(words)[-250:]


# ---------- tables ----------

def split_header(rows: list[list]) -> tuple[list[list], list[list]]:
    """Separate header rows from data rows. A header continues while the first cell is empty
    and the row holds no figures."""
    n = 1
    while n < len(rows) and not rows[n][0] and not any(AMOUNT.search(c or "") for c in rows[n]):
        n += 1
    return rows[:n], rows[n:]


def tidy_table(rows: list[list]) -> tuple[list[str], list[list[str]]]:
    """Turn PyMuPDF's raw grid into one header row and clean data rows.

    PyMuPDF splits visually merged cells into extra columns with no heading. Those columns are
    folded into the heading they belong to: None continues the cell on the left, "" the one on the right.
    """
    header_rows, data = split_header(rows)
    width = len(rows[0])
    names = [" ".join(" ".join((r[c] or "").split()) for r in header_rows).strip() for c in range(width)]
    headed = [c for c in range(width) if names[c]]
    if not headed:
        return [], []

    target = {}
    for c in range(width):
        left = [h for h in headed if h <= c]
        right = [h for h in headed if h >= c]
        continues_left = all(r[c] is None for r in header_rows)
        target[c] = left[-1] if left and (continues_left or not right) else right[0]

    tidy = []
    for row in data:
        cells = {h: [] for h in headed}
        for c, value in enumerate(row):
            value = " ".join((value or "").split())
            if value and value not in cells[target[c]]:
                cells[target[c]].append(value)
        if any(cells.values()):
            tidy.append([" ".join(cells[h]) for h in headed])
    return [names[h] for h in headed], tidy


def to_markdown(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def split_rows(header: list[str], rows: list[list[str]], limit: int = MAX_TABLE_CHARS) -> list[list]:
    """Group rows into parts that fit within `limit` characters as markdown."""
    parts, size = [[]], len(to_markdown(header, []))
    base = size
    for row in rows:
        row_size = sum(len(cell) + 3 for cell in row) + 2
        if parts[-1] and size + row_size > limit:
            parts.append([])
            size = base
        parts[-1].append(row)
        size += row_size
    return parts


def extract_tables(page: fitz.Page) -> list[tuple[str, str]]:
    """Return (search summary, full markdown table) for each table that holds figures."""
    results = []
    for table in page.find_tables().tables:
        header, rows = tidy_table(table.extract())
        figures = sum(bool(AMOUNT.search(cell)) for row in rows for cell in row)
        if len(header) < 2 or figures < 2:
            continue
        caption = caption_above(page, table.bbox[1])
        for part in split_rows(header, rows):
            labels = "; ".join(" ".join(c for c in row if not AMOUNT.search(c))[:80] for row in part)
            summary = f"Table: {caption}\nColumns: {', '.join(header)}\nRows: {labels}"
            results.append((summary[:CHUNK_SIZE], f"Table: {caption}\n{to_markdown(header, part)}"))
    return results


# ---------- images ----------

def describe_image(page: fitz.Page) -> str:
    """Render the part of a page that holds its images and have the vision model describe it.
    Returns the captions and the description, or "" if the images hold no information."""
    images = classify_page(page, extract_text(page)).images
    area = fitz.Rect(images[0])
    for rect in images[1:]:
        area |= rect  # grow to cover every image
    description = describe_picture(page.get_pixmap(clip=area, dpi=IMAGE_DPI).tobytes("png"))
    if "NO_DATA" in description:
        return ""
    captions = " / ".join(filter(None, (caption_above(page, r.y0) for r in images)))
    return f"Image: {captions}\n{description}"


# ---------- pipeline ----------

def ingest(pdf_path: Path, conn: sqlite3.Connection, progress=None) -> dict:
    """Extract text and tables, replacing any earlier version of the document.
    Pages with images are marked "pending" for ingest_images()."""
    doc, section = pdf_path.name, "COVER"
    page_rows, chunk_rows = [], []
    with fitz.open(pdf_path) as pdf:
        for num, page in enumerate(pdf, 1):
            text = extract_text(page)
            info = classify_page(page, text)
            section = find_section(text, section)
            page_rows.append((doc, num, section, text, "pending" if info.images else "none"))
            for i, chunk in enumerate(split_text(text)):
                chunk_rows.append((doc, num, section, "text", i, chunk, chunk))
            if info.has_tables:
                for i, (summary, table) in enumerate(extract_tables(page)):
                    chunk_rows.append((doc, num, section, "table", i, summary, table))
            if progress:
                progress(num, len(pdf))

    with conn:  # one transaction
        conn.execute("DELETE FROM pages WHERE doc = ?", (doc,))
        conn.execute("DELETE FROM chunks WHERE doc = ?", (doc,))
        conn.executemany("INSERT INTO pages VALUES (?, ?, ?, ?, ?)", page_rows)
        insert_chunks(conn, chunk_rows)
    return {
        "pages": len(page_rows),
        "text": sum(r[3] == "text" for r in chunk_rows),
        "tables": sum(r[3] == "table" for r in chunk_rows),
        "image_pages": sum(r[4] == "pending" for r in page_rows),
    }


def ingest_images(pdf_path: Path, conn: sqlite3.Connection, progress=None) -> tuple[int, int]:
    """Describe every pending page and return (done, still pending).
    Each page is saved as it finishes, so a run stopped by a rate limit can be continued later."""
    doc = pdf_path.name
    todo = conn.execute("SELECT page, section FROM pages WHERE doc = ? AND image_status = 'pending' "
                        "ORDER BY page", (doc,)).fetchall()
    if not GROQ_API_KEY:
        return 0, len(todo)
    done = 0
    with fitz.open(pdf_path) as pdf:
        for num, section in todo:
            try:
                description = describe_image(pdf[num - 1])
            except APIError as e:
                print(f"Stopped at page {num}: {e}")
                break
            with conn:
                if description:
                    insert_chunks(conn, [(doc, num, section, "image", 0,
                                          description[:CHUNK_SIZE], description)])
                conn.execute("UPDATE pages SET image_status = 'done' WHERE doc = ? AND page = ?", (doc, num))
            done += 1
            if progress:
                progress(done, len(todo))
    return done, len(todo) - done


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--images", action="store_true", help="describe pending images")
    args = parser.parse_args()
    with closing(get_db()) as conn:
        if args.images:
            done, left = ingest_images(args.pdf, conn, lambda d, t: print(f"{d}/{t} images", flush=True))
            print(f"{args.pdf.name}: {done} described, {left} pending")
        else:
            print(args.pdf.name, ingest(args.pdf, conn))
