"""Fetch the UCSD Goodreads Book Graph dumps from the lab's HTTP mirror.

The dataset authors require citations; see docs/references.md.
"""

from __future__ import annotations

import logging
from pathlib import Path

from novel_popularity.config import data_dir
from novel_popularity.download import fetch_file

logger = logging.getLogger(__name__)

BASE_URL = "https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/"

REQUIRED_DUMPS: tuple[str, ...] = (
    "goodreads_books.json.gz",
    "goodreads_book_authors.json.gz",
    "goodreads_book_genres_initial.json.gz",
    "goodreads_book_works.json.gz",
)
"""What the work-level table is built from; about 2.1 GB."""

READER_DUMPS: tuple[str, ...] = (
    "book_id_map.csv",
    "goodreads_reviews_dedup.json.gz",
    "goodreads_interactions.csv",
    "user_id_map.csv",
)
"""Individual ratings and review text; about 9.3 GB, read by nothing here."""

DUMPS: tuple[str, ...] = REQUIRED_DUMPS + READER_DUMPS


def goodreads_dir() -> Path:
    return data_dir() / "goodreads"


def download(name: str, *, force: bool = False) -> Path:
    """Download one dump; see :func:`novel_popularity.download.fetch_file`."""
    if name not in DUMPS:
        raise KeyError(f"unknown dump {name!r}; known: {sorted(DUMPS)}")
    return fetch_file(BASE_URL + name, goodreads_dir() / name, force=force)


def download_all(
    names: tuple[str, ...] = REQUIRED_DUMPS, *, force: bool = False
) -> dict[str, Path]:
    """Fetch several dumps in sequence, skipping any already present."""
    return {name: download(name, force=force) for name in names}
