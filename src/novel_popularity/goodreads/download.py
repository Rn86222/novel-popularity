"""Fetch the UCSD Goodreads Book Graph dumps.

Files come from the lab's plain-HTTP mirror rather than the Google Drive links
on the project page: Drive serves large files behind a confirmation interstitial
and throttles repeated access, while the mirror supports ranged resumption.

Citation required by the dataset authors:
    Mengting Wan, Julian McAuley. "Item Recommendation on Monotonic Behavior
    Chains", RecSys 2018.
    Mengting Wan, Rishabh Misra, Ndapa Nakashole, Julian McAuley. "Fine-Grained
    Spoiler Detection from Large-Scale Review Corpora", ACL 2019.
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
"""What the work-level table is built from, and all the pipeline reads.

About 2.1 GB together. The book-level dump carries the average rating and how
many ratings stand behind it, which the reported outcomes are computed from;
works collapses editions to one row, authors supplies each author's total
ratings, genres the shelf shares.
"""

READER_DUMPS: tuple[str, ...] = (
    "book_id_map.csv",
    "goodreads_reviews_dedup.json.gz",
    "goodreads_interactions.csv",
    "user_id_map.csv",
)
"""Individual ratings and review text: about 9.3 GB, read by nothing here.

They were fetched to measure the spread of ratings *within* a book, which the
book-level average discards and which is several times the spread of book
means. That figure is now estimated by moments from the book-level dump
instead (:mod:`novel_popularity.shrinkage`), so these are off the reproduction
path. They stay listed because a reader-level analysis needs them, and because
the exploratory work recorded in docs/FINDINGS.md used them.
"""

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
    """Fetch several dumps in sequence, skipping any already present.

    Defaults to what the pipeline reads rather than to everything: the
    reader-level dumps are four times the size and no code here opens them.
    """
    return {name: download(name, force=force) for name in names}
