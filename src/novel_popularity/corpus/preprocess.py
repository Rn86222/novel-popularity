"""Reduce a Gutenberg text to continuous prose before it is scored.

Blank-line paragraphs with the sub-five-word ones discarded: the preprocessing of
the closest published work of the same design, and the rule
docs/GUTENBERG_REPORT.md was produced with. :mod:`.sentences` supersedes it.

This has to happen *before* scoring, not after. Surprisal at a token is
conditioned on everything preceding it inside the window, so dropping a table of
contents from the measurement afterwards still leaves it in the context of the
following two thousand tokens. Only which books to keep, and which of the
resulting tokens to average, can be decided later.
"""

from __future__ import annotations

import re

from .units import MIN_UNIT_CHARS, long_enough

MIN_PARAGRAPH_WORDS = 5
"""Paragraphs below this length are structural furniture, not prose.

In words, which only measures a paragraph in a writing system that spaces
them; :data:`~.units.MIN_UNIT_CHARS` is the same threshold for one that does
not, and :func:`~.units.long_enough` chooses between them."""

_PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
"""Splits on a blank line, tolerating the \\r\\n line endings this corpus uses."""


def to_prose(
    text: str, *, min_words: int = MIN_PARAGRAPH_WORDS, min_chars: int = MIN_UNIT_CHARS
) -> str:
    """Keep the paragraphs that are prose, joined by single newlines.

    Whitespace inside a paragraph is collapsed to single spaces, undoing hard
    wrapping: whitespace tokens are nearly free to predict, so a book that keeps
    twice as many of them has its mean surprisal shifted for reasons that have
    nothing to do with its prose.
    """
    kept = []
    for paragraph in _PARAGRAPH_BREAK.split(text):
        collapsed = " ".join(paragraph.split())
        if long_enough(collapsed, min_words=min_words, min_chars=min_chars):
            kept.append(collapsed)
    return "\n".join(kept)
