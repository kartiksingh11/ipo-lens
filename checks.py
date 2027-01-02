"""Checks that run on every answer: cited pages, figures and claims."""

import json
import logging
import re

from groq import APIError

from config import HELPER_MODEL
from llm import chat

log = logging.getLogger(__name__)

# Matches "(page 6)", "pages 6 and 261", "page 6, 12".
CITATION = re.compile(r"\bpages?\s+(\d+(?:\s*(?:,|and|&|-|–)\s*(?:pages?\s+)?\d+)*)", re.I)
# gpt-oss sometimes writes "【174】" or "【174†L1-L5】" instead of "(page 174)".
BRACKET_CITATION = re.compile(r"【\s*(?:pages?\s*)?(\d+(?:\s*[,;]\s*\d+)*)[^】]*】", re.I)
NUMBER = re.compile(r"\d+(?:,\d+)*(?:\.\d+)?")
LIST_MARKER = re.compile(r"^\s*\d+[.)]\s", re.M)

CLAIM_PROMPT = """You check answers about an IPO prospectus against its SOURCE text.
List each statement in the ANSWER that the SOURCE contradicts or does not support.
Different wording, rounding or an incomplete answer is fine. Ignore the page citations.
Reply as JSON: {"unsupported": ["statement", ...]}. Use an empty list if everything is supported."""


def cited_pages(answer: str) -> list[int]:
    """Return every page number cited in the answer."""
    groups = CITATION.findall(answer) + BRACKET_CITATION.findall(answer)
    return sorted({int(n) for group in groups for n in re.findall(r"\d+", group)})


def numbers_in(text: str) -> set[str]:
    """Return the numbers in a text, without thousands separators."""
    return {n.replace(",", "") for n in NUMBER.findall(text)}


def without_citations(answer: str) -> str:
    """Return the answer without page citations and list numbers."""
    return LIST_MARKER.sub("", CITATION.sub("", BRACKET_CITATION.sub("", answer)))


def unsupported_numbers(answer: str, source: str) -> list[str]:
    """Return figures in the answer that do not appear in the source."""
    return sorted(numbers_in(without_citations(answer)) - numbers_in(source))


def unsupported_claims(answer: str, source: str) -> tuple[list[str] | None, int]:
    """Ask a second model which statements the source does not support.
    Returns (statements, tokens used); statements is None if the check could not run."""
    try:
        reply = chat([{"role": "system", "content": CLAIM_PROMPT},
                      {"role": "user", "content": f"SOURCE:\n{source}\n\nANSWER:\n{answer}"}],
                     model=HELPER_MODEL, json_mode=True)
        return [str(s) for s in json.loads(reply.text)["unsupported"]], reply.tokens
    except (APIError, ValueError, KeyError, TypeError) as e:
        log.warning("Claim check skipped: %s", e)
        return None, 0
