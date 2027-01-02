"""Show a cited PDF page as an image, with the words that support the answer highlighted."""

import re
from pathlib import Path

import fitz  # PyMuPDF

from checks import NUMBER, without_citations
from config import PDF_DIRS

PHRASE = 4  # this many words in a row must match between the answer and the page
IMAGE_DPI = 110


def find_pdf(doc: str) -> Path | None:
    """Return the path of an indexed document, if its PDF is still on disk."""
    paths = (folder / Path(doc).name for folder in PDF_DIRS)
    return next((path for path in paths if path.is_file()), None)


def supporting_words(answer: str, words: list[str]) -> set[int]:
    """Return the positions of page words that repeat a figure or a phrase from the answer."""
    answer = without_citations(answer)
    figures = {n for n in NUMBER.findall(answer) if len(n) > 2}
    found = {i for i, word in enumerate(words) if figures & set(NUMBER.findall(word))}

    def plain(word: str) -> str:
        return re.sub(r"\W", "", word.lower())

    said = [w for w in map(plain, re.split(r"[\s\u2010-\u2015/-]+", answer)) if w]
    phrases = {tuple(said[i : i + PHRASE]) for i in range(len(said) - PHRASE + 1)}
    page = [(i, plain(part)) for i, word in enumerate(words)
            for part in re.split(r"[\u2010-\u2015/-]+", word) if plain(part)]
    for start in range(len(page) - PHRASE + 1):
        window = page[start : start + PHRASE]
        if tuple(word for _, word in window) in phrases:
            found.update(i for i, _ in window)
    return found


def page_image(doc: str, number: int, answer: str) -> bytes | None:
    """Return a page as PNG with the supporting words highlighted, or None without the PDF."""
    path = find_pdf(doc)
    if path is None:
        return None
    with fitz.open(path) as pdf:
        if not 1 <= number <= len(pdf):
            return None
        page = pdf[number - 1]
        words = page.get_text("words")  # (x0, y0, x1, y1, text, ...)
        for i in supporting_words(answer, [w[4] for w in words]):
            page.add_highlight_annot(fitz.Rect(words[i][:4]))
        return page.get_pixmap(dpi=IMAGE_DPI).tobytes("png")
