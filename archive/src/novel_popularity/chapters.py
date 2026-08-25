"""Where chapters begin, and whether the surprisal series notices.

Every other analysis here asks whether a summary of the series predicts
popularity. This asks something prior and cheaper: does the series respond to
narrative structure at all? A measure that does not is not producing negative
evidence about narrative when it fails to predict — it is failing to measure.

Chapter starts are the only structure this corpus marks explicitly. The
preprocessing removes the headings, being shorter than its paragraph floor, so
their positions have to be reconstructed from the original paragraph sequence
and located in the prose that survived.

That removal is also the standing rival explanation. With headings gone the
model reads straight from the end of one chapter into the start of the next with
no marker, and surprisal would rise at such a cut whatever the prose was doing.
:func:`prose_and_boundaries` therefore takes ``keep_headings``, so the same
books can be scored both ways and the difference attributed.
"""

from __future__ import annotations

import re

import numpy as np
import numpy.typing as npt

from novel_popularity.corpus.preprocess import _PARAGRAPH_BREAK, MIN_PARAGRAPH_WORDS

Series = npt.NDArray[np.float64]

_DIVISION = "chapter|book|part|canto|volume|letter|act|scene"
_SPELLED = (
    "first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|"
    "eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|"
    "eighteenth|nineteenth|twentieth|"
    "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve"
)

HEADING = re.compile(
    rf"^\s*({_DIVISION})\b[\s.:]*([ivxlcdm\d]|(?:{_SPELLED})\b)",
    re.IGNORECASE,
)
"""A heading names a division and then numbers it. Requiring the number keeps
out sentences that merely open with the word — "Part of the difficulty was..."
is not a chapter start.

Spelled-out numbers are included because they are common in this corpus and
their absence was measurable: an earlier version matched digits and roman
numerals only, and returned no chapters at all for Treasure Island, Jekyll and
Hyde and Heart of Darkness."""

BARE_NUMERAL = re.compile(r"^\s*([ivxlcdm]{1,7}|\d{1,3})\s*[.:]?\s*$", re.IGNORECASE)
"""Some books number chapters and nothing else. Anchored at both ends so that it
cannot match a line of prose beginning with a numeral."""


def is_heading(paragraph: str) -> bool:
    return bool(HEADING.match(paragraph) or BARE_NUMERAL.match(paragraph))


def prose_and_boundaries(
    raw: str, *, keep_headings: bool = False, min_words: int = MIN_PARAGRAPH_WORDS
) -> tuple[str, list[int]]:
    """The prose to score, and character offsets of chapter starts within it.

    With ``keep_headings`` the heading paragraph is retained and the boundary is
    placed at its first character; without it the heading is dropped, as
    :func:`~.corpus.preprocess.to_prose` does, and the boundary falls at the
    join between the chapters it separated.
    """
    kept: list[str] = []
    length = 0
    offsets: list[int] = []

    for paragraph in _PARAGRAPH_BREAK.split(raw):
        collapsed = " ".join(paragraph.split())
        heading = is_heading(collapsed)
        if heading:
            offsets.append(length)
        if len(collapsed.split()) >= min_words or (heading and keep_headings and collapsed):
            kept.append(collapsed)
            length += len(collapsed) + 1  # the newline the paragraphs are joined with
    return "\n".join(kept), offsets


def boundary_columns(
    offsets: list[int],
    token_starts: Series,
    n_tokens: int,
    *,
    n_positions: int,
    tokens_per_point: int,
) -> list[int]:
    """Grid column for each boundary, from exact token offsets.

    Mirrors ``features.multiscale.scale_position_energy``: the scored series
    drops token 0, is averaged in blocks of ``tokens_per_point``, and the points
    are cut into ``n_positions`` columns.
    """
    n_reduced = max((n_tokens - 1) // tokens_per_point, 1)
    columns = []
    for offset in offsets:
        token = int(np.searchsorted(token_starts, offset))
        reduced = max(token - 1, 0) // tokens_per_point
        if reduced < n_reduced:
            columns.append(int((reduced * n_positions) // n_reduced))
    return columns


def elevation_at(
    strength: Series,
    columns: list[int],
    *,
    tolerance: int,
    n_permutations: int,
    rng: np.random.Generator,
    offset: int = 0,
) -> tuple[float, float, float]:
    """Standardised energy at the marked columns, its p-value, and the coverage.

    The null is the book's own columns, drawn at random in the same number, so a
    book that is loud everywhere scores zero rather than scoring high. Coverage
    is returned because the comparison becomes vacuous as the marked windows
    approach the whole book: at full coverage the marked mean *is* the grand
    mean, and a book with hundreds of chapters reaches that with any tolerance
    at all.

    ``offset`` shifts the window forward, away from the boundary itself. Centred
    on the boundary the measurement cannot separate two things: the prose of a
    chapter opening being less predictable, and there simply being a
    discontinuity in the token stream — a seam where the heading was cut out, or
    the heading line itself when it is kept. Both produce a rise at the join
    whatever the following prose does. Shifted past it, only the opening passage
    is in the window.
    """
    standardised = (strength - strength.mean()) / strength.std()
    marked = np.unique(
        np.clip(
            np.concatenate(
                [np.arange(c + offset - tolerance, c + offset + tolerance + 1) for c in columns]
            ),
            0,
            standardised.shape[0] - 1,
        )
    )
    observed = float(standardised[marked].mean())
    null = np.array(
        [
            float(
                standardised[
                    rng.choice(standardised.shape[0], marked.shape[0], replace=False)
                ].mean()
            )
            for _ in range(n_permutations)
        ]
    )
    return observed, float((null >= observed).mean()), marked.shape[0] / standardised.shape[0]
