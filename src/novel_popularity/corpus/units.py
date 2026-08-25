"""How long a unit of text is, without assuming spaces between words.

Both preprocessing rules separate prose from furniture by length. Counting
whitespace-separated words does that for English and returns 1 for every Japanese
paragraph, discarding a whole corpus without raising.

Only Han and kana are treated as unspaced. Hangul is spaced; Thai is not, but
there is no Thai text here to set a threshold against.
"""

from __future__ import annotations

import re
from typing import Final

MIN_UNIT_CHARS: Final = 10
"""Length below which an unspaced unit without terminal punctuation is furniture.

Measured on 60 books of 青空文庫: units not ending in terminal punctuation are
chapter numerals (`一`, `十三`) and separators (`×`), four characters or fewer,
25th percentile 3 against a median of 14. Corpus-specific, like
:data:`~.sentences.MIN_UNIT_WORDS`: re-measure it on a new collection.
"""

_UNSPACED: Final = re.compile(
    r"[぀-ヿ"  # hiragana, katakana
    r"㐀-䶿一-鿿豈-﫿"  # Han
    r"、-〿"  # CJK punctuation: 、。「」《》 and the rest
    r"！-･"  # full-width forms, then halfwidth katakana
    r"]"
)
"""Punctuation counts as part of the script it is written in: without it a short
unit is tipped over the line by the full stop at the end of it."""


def spaces_words(text: str) -> bool:
    """Whether this text's writing system separates its words with spaces.

    Decided per unit, since a collection can hold both. A Latin word inside a
    Japanese sentence does not make the sentence spaced, so the test is which
    script carries the unit.
    """
    body = "".join(text.split())
    if not body:
        return True
    return 2 * len(_UNSPACED.findall(body)) < len(body)


def long_enough(text: str, *, min_words: int, min_chars: int = MIN_UNIT_CHARS) -> bool:
    """Whether ``text`` is long enough to be prose rather than furniture."""
    stripped = text.strip()
    if spaces_words(stripped):
        return len(stripped.split()) >= min_words
    return len(stripped) >= min_chars
