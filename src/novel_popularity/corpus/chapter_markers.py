"""Whether a line of text marks the start of a chapter, after Chapter Captor's regex rules.

Pethe et al. (2020), ``header-annotation/regex_util.py`` in github.com/sbu-dsl/chapter-captor
(MIT): a description word, then a number, then an optional title. See docs/PIPELINE.md.
"""

from __future__ import annotations

import re
from typing import Final

_ONES: Final = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
_TEENS: Final = [
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_TENS: Final = ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_IRREGULAR_ORDINALS: Final = {
    "one": "first",
    "two": "second",
    "three": "third",
    "five": "fifth",
    "eight": "eighth",
    "nine": "ninth",
    "twelve": "twelfth",
}


def _cardinal(n: int) -> str:
    if n < 10:
        return _ONES[n - 1]
    if n < 20:
        return _TEENS[n - 10]
    if n < 100:
        return _TENS[n // 10 - 2] + (f"-{_ONES[n % 10 - 1]}" if n % 10 else "")
    if n == 100:
        return "one hundred"
    if n == 200:
        return "two hundred"
    return f"one hundred and {_cardinal(n - 100)}"


def _ordinal(cardinal: str) -> str:
    *head, last = cardinal.split("-")
    if last in _IRREGULAR_ORDINALS:
        last = _IRREGULAR_ORDINALS[last]
    elif last.endswith("y"):
        last = last[:-1] + "ieth"
    else:
        last += "th"
    return "-".join([*head, last])


def _word_numbers() -> str:
    words = {w for n in range(1, 201) for w in (_cardinal(n), _ordinal(_cardinal(n)))}
    # Longest first, so "twenty-one" wins over "twenty"; hyphens may be spaced or missing.
    ordered = sorted(words, key=len, reverse=True)
    return "|".join(
        re.escape(w).replace(r"\-", r"\s*-?\s*").replace(r"\ ", r"\s+") for w in ordered
    )


_WORD_NUMBER: Final = _word_numbers()
_ROMAN_UPPER: Final = r"(?=[MDCLXVI])M*(?:C[MD]|D?C{0,3})(?:X[CL]|L?X{0,3})(?:I[XV]|V?I{0,3})"
_ROMAN_LOWER: Final = _ROMAN_UPPER.lower()
_DIGITS: Final = r"\d{1,3}"
"""Chapter numbers run to three digits; four are a year (``1904``)."""

_NUMBER: Final = (
    rf"(?:{_ROMAN_UPPER}|{_ROMAN_LOWER}|{_DIGITS}|(?i:{_WORD_NUMBER}))(?![A-Za-z0-9'\"])"
)
_DESCRIPTION: Final = (
    r"(?i:chapter|chap\.?|part|book|story|letter|volume|vol\.?|case)"
    r"\s*(?i:the\s+|no\.?\s*|number\s+)?"
)
_PAGE_ANCHOR: Final = r"(?:\[\s*(?:p(?:g|age)?\.?\s*)?[\divxlcIVXLC]+\s*\]\s*|p\.\s*\d+\s*)?"
_PUNCTUATION: Final = r"[^\w\s]*"

_WITH_DESCRIPTION: Final = re.compile(
    rf"^{_PAGE_ANCHOR}{_PUNCTUATION}\s*{_DESCRIPTION}{_PUNCTUATION}\s*{_NUMBER}"
)
_NUMBER_ALONE: Final = re.compile(
    rf"^{_PAGE_ANCHOR}{_PUNCTUATION}\s*{_NUMBER}\s*{_PUNCTUATION}\s*$"
)
_NUMBER_THEN_TITLE: Final = re.compile(
    rf"^{_PAGE_ANCHOR}{_PUNCTUATION}\s*{_NUMBER}\s*{_PUNCTUATION}\s+[\"'\u201c\u2018(\[A-Z]"
)
_FIGURE_ALONE: Final = re.compile(
    rf"^{_PAGE_ANCHOR}{_PUNCTUATION}\s*(?:{_ROMAN_UPPER}|{_DIGITS})(?![A-Za-z0-9])\s*{_PUNCTUATION}\s*$"
)
_NARRATIVE_DIVISION: Final = re.compile(rf"^{_PAGE_ANCHOR}\W*(?i:prologue|epilogue|proem)\b")
"""Not in Chapter Captor's rules; part of the narrative all the same."""


def is_chapter_marker(text: str, *, in_paragraph: bool = False) -> bool:
    """Whether ``text`` names a chapter: ``CHAPTER THE SECOND``, ``XII.``, ``IV. The Spy``.

    In a plain paragraph a number must stand alone as figures: ``One.`` and ``I did.``
    there are dialogue, not headings.
    """
    stripped = " ".join(text.split())
    if _WITH_DESCRIPTION.match(stripped) or _NARRATIVE_DIVISION.match(stripped):
        return True
    if in_paragraph:
        return bool(_FIGURE_ALONE.match(stripped))
    return bool(_NUMBER_ALONE.match(stripped) or _NUMBER_THEN_TITLE.match(stripped))
