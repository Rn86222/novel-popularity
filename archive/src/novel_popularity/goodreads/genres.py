"""Genre shares from the Goodreads shelf counts.

Genre is the rival explanation left standing after the within-author estimate:
author, era and house style cannot differ between two books by one writer, but
genre can. Formulaic genres are more predictable word to word, which lowers
surprisal, and they are also read more — so they would produce the observed
association with no information dynamics involved.

The labels come from readers' shelves, which has one consequence that decides
how they are used here: the counts scale with how many people shelved the book,
so they carry popularity directly. Only the *shares* are usable as controls.
Their total is dropped rather than offered as a feature.
"""

from __future__ import annotations

import gzip
import json
import logging
import re
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from novel_popularity.config import data_dir

logger = logging.getLogger(__name__)

GENRE_FILE = "goodreads_book_genres_initial.json.gz"
_NON_ALPHANUMERIC = re.compile(r"[^a-z0-9]+")


def genre_column(name: str) -> str:
    """Column name for one genre label.

    The labels are phrases with commas and hyphens — "history, historical
    fiction, biography" — which have to survive into something a formula and a
    parquet file can both hold.
    """
    return "genre_" + _NON_ALPHANUMERIC.sub("_", name.strip().lower()).strip("_")


def shares_from_counts(counts: dict[str, int]) -> dict[str, float]:
    """Normalise one book's shelf counts to shares of its own total.

    A book with no shelvings at all returns an empty mapping rather than zeros:
    "nobody assigned a genre" and "assigned no genre" are different states, and
    filling the second with the first would put unshelved books at the origin of
    the genre space alongside each other.
    """
    total = sum(counts.values())
    if total <= 0:
        return {}
    return {genre_column(name): value / total for name, value in counts.items()}


def load_genre_shares(book_ids: Iterable[str], path: Path | None = None) -> pd.DataFrame:
    """Genre shares for the requested Goodreads book ids.

    Returns one row per book that has at least one shelving, indexed by
    ``book_id``, with a column per genre seen. Missing genres are zero within a
    row that exists; books with no shelvings do not get a row.
    """
    source = path or data_dir() / "goodreads" / GENRE_FILE
    wanted = {str(book_id) for book_id in book_ids}
    rows: dict[str, dict[str, float]] = {}

    with gzip.open(source, "rt") as handle:
        for line in handle:
            record = json.loads(line)
            book_id = str(record["book_id"])
            if book_id not in wanted:
                continue
            shares = shares_from_counts(record.get("genres") or {})
            if shares:
                rows[book_id] = shares

    frame = pd.DataFrame.from_dict(rows, orient="index").fillna(0.0)
    frame.index.name = "book_id"
    logger.info(
        "%d of %d books carry at least one shelving across %d genres",
        len(frame),
        len(wanted),
        frame.shape[1],
    )
    return frame.sort_index(axis=1)


def attach_genre_shares(
    frame: pd.DataFrame, *, book_id_column: str = "primary_book_id", path: Path | None = None
) -> tuple[pd.DataFrame, list[str]]:
    """Join genre shares onto a feature table, returning it and the new columns.

    Books without shelvings keep their row and get missing values, so that a
    caller can see how much of the sample a genre-controlled estimate rests on
    instead of silently losing it.
    """
    keys = frame[book_id_column].astype(str)
    shares = load_genre_shares(keys.dropna(), path=path)
    aligned = shares.reindex(keys.to_numpy())
    aligned.index = frame.index
    return pd.concat([frame, aligned], axis=1), list(shares.columns)
