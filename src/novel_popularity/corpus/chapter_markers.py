"""Whether a line of text marks the start of a chapter, after Chapter Captor's regex rules.

Pethe et al. (2020), ``header-annotation/regex_util.py`` in github.com/sbu-dsl/chapter-captor
(MIT): a description word, then a number, then an optional title. See docs/pipeline.md.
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
    rf"^{_PAGE_ANCHOR}{_PUNCTUATION}\s*(?:{_ROMAN_UPPER}|{_ROMAN_LOWER}|{_DIGITS})(?![A-Za-z0-9'\"])"
    rf"(?:\s*[.:\u2014\u2013-]+\s*|\s+)[\"'\u201c\u2018(\[A-Z]"
)
"""``IV. The Spy``. Not a number word: ``Second Edition`` and ``Seventh Thousand`` are imprints."""
_FIGURE_ALONE: Final = re.compile(
    rf"^{_PAGE_ANCHOR}(?:{_ROMAN_UPPER}|{_DIGITS})(?![A-Za-z0-9])\s*[.:\u2014\u2013-]?\s*$"
)
_DESCRIPTION_IN_PARAGRAPH: Final = re.compile(
    rf"^{_PAGE_ANCHOR}{_DESCRIPTION}[.:]?\s*{_NUMBER}\s*(?:[.:\u2014\u2013-]|$)"
)
"""``CHAPTER I.`` or ``CHAPTER I.—THE START``, not dialogue such as ``Chap I 'ad a row``."""
_NARRATIVE_DIVISION: Final = re.compile(
    rf"^{_PAGE_ANCHOR}\W*(?i:(?:the\s+)?(?:prologue|epilogue|proem|prelude))\b"
)
_NARRATIVE_IN_PARAGRAPH: Final = re.compile(
    rf"^{_PAGE_ANCHOR}\W*(?i:prologue|epilogue|proem|prelude)\W*$"
)
"""A paragraph is a heading only if it is the word alone: ``The prelude of a ballad`` is text."""
"""Not in Chapter Captor's rules; part of the narrative all the same."""
_PLAIN_ONE: Final = re.compile(rf"^{_PAGE_ANCHOR}{_PUNCTUATION}\s*I\s+\S")
"""``I THE START`` or the pronoun: ``I DEDICATE THIS BOOK``, ``"I DECIDED I WOULD"``."""
_PLAIN_TWO: Final = re.compile(rf"^{_PAGE_ANCHOR}{_PUNCTUATION}\s*II\s+[\"'\u201c\u2018(\[A-Z]")


def numbers_plain_titles(text: str) -> bool:
    """Whether a heading reads ``II THE NEXT``: then ``I THE START`` in its book is a number."""
    return bool(_PLAIN_TWO.match(" ".join(text.split())))


def is_chapter_marker(text: str, *, in_paragraph: bool = False, plain_one: bool = True) -> bool:
    """Whether ``text`` names a chapter: ``CHAPTER THE SECOND``, ``XII.``, ``IV. The Spy``.

    A plain paragraph must hold only the number, as figures, or a description word and
    a number followed by punctuation: ``One.``, ``"I!"`` and ``I did.`` there are dialogue.
    ``I`` and a word with nothing between is a number only if ``plain_one``.
    """
    stripped = " ".join(text.split())
    if in_paragraph and _NARRATIVE_IN_PARAGRAPH.match(stripped):
        return True
    if not in_paragraph and _NARRATIVE_DIVISION.match(stripped):
        return True
    if not plain_one and _PLAIN_ONE.match(stripped):
        return False
    if in_paragraph:
        return bool(_DESCRIPTION_IN_PARAGRAPH.match(stripped) or _FIGURE_ALONE.match(stripped))
    return bool(
        _WITH_DESCRIPTION.match(stripped)
        or _NUMBER_ALONE.match(stripped)
        or _NUMBER_THEN_TITLE.match(stripped)
    )


_DIVISION_WORD: Final = re.compile(
    rf"^{_PAGE_ANCHOR}{_PUNCTUATION}\s*(?i:(?:the\s+)?(chapter|chap|part|book|story|letter|volume|"
    r"vol|case|prologue|epilogue|proem|prelude))\b"
)


def division(text: str) -> str | None:
    """The word naming the division (``chapter``, ``book``, ``story``); None for a bare number."""
    match = _DIVISION_WORD.match(" ".join(text.split()))
    if match is None:
        return None
    word = match.group(1).lower()
    return {"chap": "chapter", "vol": "volume"}.get(word, word)


def has_description(text: str) -> bool:
    """Whether the marker names its division (``CHAPTER``, ``BOOK``) rather than a bare number."""
    stripped = " ".join(text.split())
    return bool(_WITH_DESCRIPTION.match(stripped) or _NARRATIVE_DIVISION.match(stripped))


_FIRST_NUMBER: Final = re.compile(rf"{_NUMBER}")
_ROMAN_VALUES: Final = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}


def _word_key(word: str) -> str:
    return re.sub(r"[\s-]+", " ", word.lower()).strip()


_WORD_VALUES: Final = {
    _word_key(word): n for n in range(1, 201) for word in (_cardinal(n), _ordinal(_cardinal(n)))
}


def chapter_number(text: str) -> int | None:
    """The number a chapter marker carries, or ``None`` for a prologue and the like."""
    stripped = re.sub(_PAGE_ANCHOR, "", " ".join(text.split()), count=1)
    stripped = re.sub(rf"^{_PUNCTUATION}\s*(?:{_DESCRIPTION})?{_PUNCTUATION}\s*", "", stripped)
    match = _FIRST_NUMBER.match(stripped)
    if match is None or not match.group():
        return None
    token = match.group()
    if token.isdigit():
        return int(token)
    if re.fullmatch(r"[ivxlcdm]+", token, re.IGNORECASE):
        return _roman_value(token.lower())
    return _WORD_VALUES.get(_word_key(token))


def _roman_value(token: str) -> int:
    total = 0
    for current, following in zip(token, [*token[1:], ""], strict=True):
        value = _ROMAN_VALUES[current]
        total += -value if following and _ROMAN_VALUES[following] > value else value
    return total
