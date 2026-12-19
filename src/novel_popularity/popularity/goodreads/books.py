"""Parse the Goodreads dumps into one row per work.

Ratings come from the work records: the edition dump holds only some editions of each work.
"""

from __future__ import annotations

import gzip
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from novel_popularity.config import ensure_dir

from .download import goodreads_dir

logger = logging.getLogger(__name__)

BOOK_FIELDS = (
    "book_id",
    "work_id",
    "title",
    "title_without_series",
    "isbn",
    "isbn13",
    "language_code",
    "ratings_count",
    "num_pages",
    "publication_year",
    "is_ebook",
    "format",
    "publisher",
)


def iter_json_lines(path: Path, *, description: str) -> Iterator[dict[str, Any]]:
    """Stream a gzipped JSON-lines dump one record at a time."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in tqdm(f, desc=description, unit=" rec", unit_scale=True):
            yield json.loads(line)


def _to_int(value: Any) -> int | None:  # noqa: ANN401 - JSON fields are untyped by nature
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _to_float(value: Any) -> float | None:  # noqa: ANN401 - JSON fields are untyped
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


WRITER_ROLES = frozenset(("", "author", "writer", "pseudonym", "co-author", "text", "with"))
ADAPTER_ROLES = ("adapt", "retold", "pencil", "inker", "letter", "colorist", "colourist")
"""Substrings of a role that make the edition an adaptation, a retelling or a comic."""


def _roles(role: object) -> list[str]:
    return [part.strip().lower() for part in str(role or "").split(",")]


def _writes(roles: list[str]) -> bool:
    return any(role in WRITER_ROLES for role in roles)


def _adapts(roles: list[str]) -> bool:
    return any(mark in role for role in roles for mark in ADAPTER_ROLES)


def build_edition_table(*, path: Path | None = None) -> pd.DataFrame:
    """One row per edition, for the fields the work records lack."""
    source = path or goodreads_dir() / "goodreads_books.json.gz"
    rows: list[dict[str, Any]] = []

    for record in iter_json_lines(source, description="books"):
        row = {field: record.get(field) for field in BOOK_FIELDS}
        row["ratings_count"] = _to_int(row["ratings_count"]) or 0
        row["num_pages"] = _to_int(row["num_pages"])
        row["publication_year"] = _to_int(row["publication_year"])
        authors = record.get("authors") or []
        roles = [_roles(a.get("role")) for a in authors]
        row["author_ids"] = [
            a["author_id"] for a, r in zip(authors, roles, strict=True) if _writes(r)
        ]
        row["adapted"] = any(_adapts(r) for r in roles)
        row["author_id"] = authors[0]["author_id"] if authors else None
        row["n_series"] = len(record.get("series") or [])
        rows.append(row)

    frame = pd.DataFrame(rows)
    logger.info("parsed %d editions", len(frame))
    return frame


def aggregate_to_works(editions: pd.DataFrame) -> pd.DataFrame:
    """Title, author and length per work, from the editions in the dump."""
    editions = editions[editions["work_id"].notna()]
    grouped = editions.groupby("work_id", sort=False)
    works = grouped.agg(n_editions_in_dump=("book_id", "count"), num_pages=("num_pages", "median"))

    # Title, language and author come from the most-rated edition.
    primary = (
        editions.sort_values("ratings_count", ascending=False)
        .groupby("work_id", sort=False)
        .first()[
            [
                "title_without_series",
                "title",
                "language_code",
                "author_id",
                "author_ids",
                "adapted",
                "isbn",
                "book_id",
            ]
        ]
        .rename(columns={"book_id": "primary_book_id"})
    )

    works = works.join(primary).reset_index()
    logger.info("aggregated %d editions into %d works", len(editions), len(works))
    return works


def work_row(record: dict[str, Any]) -> dict[str, Any]:
    """Ratings over all of a work's editions, and its original publication."""
    ratings_count = _to_int(record.get("ratings_count")) or 0
    ratings_sum = _to_int(record.get("ratings_sum")) or 0
    return {
        "work_id": record["work_id"],
        "ratings_count": ratings_count,
        "average_rating": ratings_sum / ratings_count if ratings_count else None,
        "text_reviews_count": _to_int(record.get("text_reviews_count")) or 0,
        "n_editions": _to_int(record.get("books_count")),
        "original_publication_year": _plausible_year(
            _to_int(record.get("original_publication_year"))
        ),
        "original_title": record.get("original_title"),
    }


def build_work_table(*, path: Path | None = None) -> pd.DataFrame:
    """One row per work from the work records; see :func:`work_row`."""
    source = path or goodreads_dir() / "goodreads_book_works.json.gz"
    return pd.DataFrame(
        [work_row(record) for record in iter_json_lines(source, description="works")]
    )


YEAR_RANGE = (-800, 2028)
"""Years outside this are sentinel values such as 32767, and are dropped."""


def _plausible_year(year: int | None) -> int | None:
    if year is None or not YEAR_RANGE[0] <= year <= YEAR_RANGE[1]:
        return None
    return year


def build_author_table(*, path: Path | None = None) -> pd.DataFrame:
    """Author-level popularity, used as a control rather than as an outcome."""
    source = path or goodreads_dir() / "goodreads_book_authors.json.gz"
    rows = [
        {
            "author_id": record["author_id"],
            "author_name": record.get("name"),
            "author_ratings_count": _to_int(record.get("ratings_count")) or 0,
            "author_average_rating": _to_float(record.get("average_rating")),
            "author_text_reviews_count": _to_int(record.get("text_reviews_count")) or 0,
        }
        for record in iter_json_lines(source, description="authors")
    ]
    return pd.DataFrame(rows)


def build_genre_table(*, path: Path | None = None) -> pd.DataFrame:
    """Dominant shelf-derived genre per edition, for genre controls."""
    source = path or goodreads_dir() / "goodreads_book_genres_initial.json.gz"
    rows = []
    for record in iter_json_lines(source, description="genres"):
        genres: dict[str, int] = record.get("genres") or {}
        top = max(genres, key=lambda g: genres[g]) if genres else None
        rows.append(
            {
                "book_id": record["book_id"],
                "genre": top,
                "genre_shelf_count": sum(genres.values()),
            }
        )
    return pd.DataFrame(rows)


def build_and_cache(*, force: bool = False) -> Path:
    """Build the work-level table once and cache it as parquet."""
    cache = ensure_dir(goodreads_dir()) / "works.parquet"
    if cache.exists() and not force:
        logger.info("using cached %s", cache)
        return cache

    editions = build_edition_table()
    works = aggregate_to_works(editions)
    works = works.merge(build_work_table(), on="work_id", how="left")
    authors = build_author_table()
    names = dict(zip(authors["author_id"], authors["author_name"], strict=True))
    works["author_names"] = works["author_ids"].map(
        lambda ids: [names[i] for i in ids if i in names]
    )
    works = works.merge(authors, on="author_id", how="left")
    works = works.merge(
        build_genre_table().rename(columns={"book_id": "primary_book_id"}),
        on="primary_book_id",
        how="left",
    )
    works.to_parquet(cache, index=False)
    logger.info("wrote %s (%d works)", cache, len(works))
    return cache


def load_works() -> pd.DataFrame:
    return pd.read_parquet(build_and_cache())
