"""Where the outcome comes from, separately from where the text comes from.

A corpus supplies novels; something else has to say how widely each was read.
For this project those are two datasets joined by title and author, but they
need not be: a collection that ships its own view counts supplies both at once,
and then :class:`Attached` is the identity.

Splitting them is what lets the outcome be replaced without touching
:mod:`novel_popularity.pipeline`, the same way :class:`~.corpus.base.Corpus`
does for the text.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd

from .goodreads.books import load_works
from .goodreads.matching import match_to_works

COUNT_COLUMN = "ratings_count"
"""How many readers, in the name the analysis reads it under.

Required, because both outcomes are built from it: on its own it gives
``log_ratings_count``, and it is also what weighs each book's average when the
rating is shrunk. Views or downloads go here when that is what a collection
counts.
"""

RATING_COLUMN = "average_rating"
"""The per-book average, which buys the primary outcome on top of the count.

Optional. Without it there is no shrunk rating, and ``run_power.py`` drops that
outcome with a warning rather than failing — what remains is the outcome the
report could not bound tightly.
"""

OUTCOME_COLUMNS = (RATING_COLUMN, COUNT_COLUMN)

CONTROL_COLUMNS = ("original_publication_year", "log_author_ratings_count")
"""The controls that do not come from the text itself.

``n_tokens`` is measured during scoring and is always available; these two are
not, and a source lacking them leaves the baseline weaker than the one the
report was measured against. Nothing enforces their presence — ``run_power.py``
records which controls it actually used.
"""

GROUP_COLUMN = "author_id"
"""What cross-validation folds are split on, so that no author is on both sides.

Required, not optional: the comparison raises without it. A source with no
author can supply the book's own id, which makes the split effectively random —
sound only if no writer appears twice.
"""


class Popularity(Protocol):
    """Attaches an outcome, and the controls that do not come from the text."""

    @property
    def label(self) -> str:
        """Identifies the source and its version, recorded on every row."""

    def attach(self, candidates: pd.DataFrame) -> pd.DataFrame:
        """Return the rows of ``candidates`` an outcome could be found for.

        Free to drop rows — a book absent from the popularity source cannot be
        analysed — but not to invent them. Adds at least one of
        :data:`OUTCOME_COLUMNS` and :data:`GROUP_COLUMN`.
        """


class Goodreads:
    """The UCSD Goodreads Book Graph, joined on normalised title and author.

    Roughly 60% of a Gutenberg draw survives the join; most of the rest is not
    in Goodreads at all.
    """

    @property
    def label(self) -> str:
        return "goodreads-book-graph"

    def attach(self, candidates: pd.DataFrame) -> pd.DataFrame:
        matched = match_to_works(candidates, load_works())
        for column in ("ratings_count", "text_reviews_count", "author_ratings_count"):
            matched[f"log_{column}"] = np.log1p(matched[column])
        return matched


class Attached:
    """For a collection that already carries its own outcome.

    The join is then a no-op: the columns arrived with the sample.
    """

    def __init__(self, label: str) -> None:
        self._label = label

    @property
    def label(self) -> str:
        return self._label

    def attach(self, candidates: pd.DataFrame) -> pd.DataFrame:
        if COUNT_COLUMN not in candidates.columns:
            raise ValueError(
                f"{COUNT_COLUMN!r} is missing; both outcomes are built from it, and "
                f"an average with no count behind it cannot be shrunk. Put views or "
                f"downloads here if that is what the collection has. "
                f"Columns present: {sorted(candidates.columns)}"
            )
        if GROUP_COLUMN not in candidates.columns:
            raise ValueError(
                f"{GROUP_COLUMN!r} is missing; folds are split on it and the "
                f"comparison raises without it. Supply the book's own id if the "
                f"collection has no author."
            )
        return candidates
