"""Parse the Goodreads book dump into a table keyed by work.

Goodreads records one row per *edition* (``book_id``). A novel with a hardback,
a paperback and three reissues therefore has its readership split across five
rows, and taking any single row understates popularity by an amount that varies
with how often the book was republished — which is itself a function of how
popular it is. Aggregating to ``work_id`` is not a tidiness step; skipping it
would bias the outcome variable in the direction of the hypothesis.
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
    "average_rating",
    "ratings_count",
    "text_reviews_count",
    "num_pages",
    "publication_year",
    "is_ebook",
    "format",
    "publisher",
)


def iter_json_lines(path: Path, *, description: str) -> Iterator[dict[str, Any]]:
    """Stream a gzipped JSON-lines dump one record at a time.

    The book dump does not fit comfortably in memory as parsed objects, so
    nothing here materialises the whole file.
    """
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


def build_edition_table(*, path: Path | None = None) -> pd.DataFrame:
    """One row per edition, with the fields needed for popularity and controls."""
    source = path or goodreads_dir() / "goodreads_books.json.gz"
    rows: list[dict[str, Any]] = []

    for record in iter_json_lines(source, description="books"):
        row = {field: record.get(field) for field in BOOK_FIELDS}
        row["ratings_count"] = _to_int(row["ratings_count"]) or 0
        row["text_reviews_count"] = _to_int(row["text_reviews_count"]) or 0
        row["average_rating"] = _to_float(row["average_rating"])
        row["num_pages"] = _to_int(row["num_pages"])
        row["publication_year"] = _to_int(row["publication_year"])
        authors = record.get("authors") or []
        row["author_id"] = authors[0]["author_id"] if authors else None
        row["n_series"] = len(record.get("series") or [])
        rows.append(row)

    frame = pd.DataFrame(rows)
    logger.info("parsed %d editions", len(frame))
    return frame


def aggregate_to_works(editions: pd.DataFrame) -> pd.DataFrame:
    """Collapse editions to works, summing readership across editions.

    ``average_rating`` is recombined as a ratings-count-weighted mean, because a
    reissue with four ratings must not carry the same weight as the printing that
    accumulated forty thousand.
    """
    editions = editions[editions["work_id"].notna()].copy()
    editions["rating_mass"] = editions["average_rating"] * editions["ratings_count"]

    grouped = editions.groupby("work_id", sort=False)
    works = grouped.agg(
        ratings_count=("ratings_count", "sum"),
        text_reviews_count=("text_reviews_count", "sum"),
        rating_mass=("rating_mass", "sum"),
        n_editions=("book_id", "count"),
        num_pages=("num_pages", "median"),
    )
    works["average_rating"] = (works["rating_mass"] / works["ratings_count"]).where(
        works["ratings_count"] > 0
    )
    works = works.drop(columns="rating_mass")

    # Represent each work by its most-rated edition: that edition's title,
    # language and author are the ones readers actually encountered.
    primary = (
        editions.sort_values("ratings_count", ascending=False)
        .groupby("work_id", sort=False)
        .first()[["title_without_series", "title", "language_code", "author_id", "isbn", "book_id"]]
        .rename(columns={"book_id": "primary_book_id"})
    )

    works = works.join(primary).reset_index()
    logger.info("aggregated %d editions into %d works", len(editions), len(works))
    return works


def build_work_table(*, path: Path | None = None) -> pd.DataFrame:
    """Work-level records, for the original publication year.

    Editions carry the year *that printing* appeared, so aggregating them gives
    the date of some reissue rather than of the novel. Taking the minimum across
    editions — which this pipeline did at first — instead picks up whichever
    edition has the most corrupt year field, and dated `A Farewell to Arms` to
    1392. The works dump records the real thing.
    """
    source = path or goodreads_dir() / "goodreads_book_works.json.gz"
    rows = [
        {
            "work_id": record["work_id"],
            "original_publication_year": _plausible_year(
                _to_int(record.get("original_publication_year"))
            ),
            "original_title": record.get("original_title"),
        }
        for record in iter_json_lines(source, description="works")
    ]
    return pd.DataFrame(rows)


YEAR_RANGE = (-800, 2028)
"""Bounds outside which a publication year is a data error, not an old book.

The field carries sentinel values — 24 works are dated 32767, the maximum of a
signed 16-bit integer — and a handful of years in the 22000s. About 0.01% of
works are affected, but a single 32767 in a regressor is enough to distort a
control, so they are dropped rather than clamped: the true year is unknown, and
inventing one is worse than admitting the gap."""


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
    """Build the work-level table once and cache it as parquet.

    Parsing 2.3M JSON records takes minutes; every downstream step reads the
    cached table instead.
    """
    cache = ensure_dir(goodreads_dir()) / "works.parquet"
    if cache.exists() and not force:
        logger.info("using cached %s", cache)
        return cache

    editions = build_edition_table()
    works = aggregate_to_works(editions)
    works = works.merge(build_work_table(), on="work_id", how="left")
    works = works.merge(build_author_table(), on="author_id", how="left")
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
