"""Length of a unit of text in words, or in characters for Japanese, which has no spaces."""

from __future__ import annotations

import re
from typing import Final

MIN_UNIT_CHARS: Final = 10
"""Shorter unspaced units without sentence-final punctuation are dropped. See docs/pipeline.md."""

_UNSPACED: Final = re.compile(
    r"[぀-ヿ"  # hiragana, katakana
    r"㐀-䶿一-鿿豈-﫿"  # Han
    r"、-〿"  # CJK punctuation: 、。「」《》 and the rest
    r"！-･"  # full-width forms, then halfwidth katakana
    r"]"
)
"""Han, kana and their punctuation."""


def spaces_words(text: str) -> bool:
    """Whether most of the text is in a script that separates words with spaces."""
    body = "".join(text.split())
    if not body:
        return True
    return 2 * len(_UNSPACED.findall(body)) < len(body)


def long_enough(text: str, *, min_words: int, min_chars: int = MIN_UNIT_CHARS) -> bool:
    """Whether ``text`` is long enough to be prose rather than a heading."""
    stripped = text.strip()
    if spaces_words(stripped):
        return len(stripped.split()) >= min_words
    return len(stripped) >= min_chars
