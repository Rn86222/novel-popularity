"""Behaviour of the shelf-derived retention measures.

Two of these encode facts about the dump that were found by measurement and are
easy to regress on: the ``read`` shelf does not exist, and shelf counts are
already per work while ratings are per edition.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pandas as pd
import pytest

from novel_popularity.goodreads.shelves import (
    READING_SHELVES,
    _shelf_counts,
    build_shelf_table,
    completion_measures,
)


def test_shelf_counts_reads_the_reading_states() -> None:
    record = {
        "popular_shelves": [
            {"count": "120", "name": "to-read"},
            {"count": "7", "name": "currently-reading"},
            {"count": "99", "name": "favourites-of-2011"},
        ]
    }
    assert _shelf_counts(record) == {"to-read": 120, "currently-reading": 7}


def test_read_is_not_a_shelf() -> None:
    """The dump carries no ``read`` shelf, so nothing may depend on one."""
    assert "read" not in READING_SHELVES
    counts = _shelf_counts({"popular_shelves": [{"count": "5", "name": "read"}]})
    assert counts == {"to-read": 0, "currently-reading": 0}


def test_shelf_counts_zero_fills_absent_states() -> None:
    assert _shelf_counts({"popular_shelves": [{"count": "3", "name": "to-read"}]}) == {
        "to-read": 3,
        "currently-reading": 0,
    }


def test_shelf_counts_survives_a_missing_field() -> None:
    assert _shelf_counts({}) == dict.fromkeys(READING_SHELVES, 0)


def test_editions_do_not_multiply_the_shelf_count(tmp_path: Path) -> None:
    """Shelf counts repeat across editions; summing them would scale by edition count."""
    path = tmp_path / "books.json.gz"
    editions = [
        {
            "work_id": "w1",
            "popular_shelves": [
                {"count": "500", "name": "to-read"},
                {"count": "20", "name": "currently-reading"},
            ],
        }
        for _ in range(7)
    ]
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for record in editions:
            f.write(json.dumps(record) + "\n")

    works = build_shelf_table(path=path)
    assert len(works) == 1
    assert works["to_read"].iloc[0] == 500
    assert works["currently_reading"].iloc[0] == 20


def _frame(reading: list[int], to_read: list[int], ratings: list[int]) -> pd.DataFrame:
    return pd.DataFrame(
        {"currently_reading": reading, "to_read": to_read, "ratings_count": ratings}
    )


def test_stall_rate_is_unmoved_by_the_backlog() -> None:
    """Two books alike among their readers share a stall rate, whatever the wishlist."""
    result = completion_measures(_frame([10, 10], [0, 10_000], [90, 90]), min_finished=10)

    assert result["stall_rate"].tolist() == [0.1, 0.1]
    assert result["conversion"].iloc[0] > result["conversion"].iloc[1]


def test_conversion_falls_as_the_backlog_grows() -> None:
    """The intention confound is real and must stay visible, not be absorbed."""
    result = completion_measures(_frame([50, 50], [0, 900], [100, 100]), min_finished=10)
    assert result["conversion"].iloc[1] < 0.2


def test_rates_are_missing_below_the_floor() -> None:
    result = completion_measures(_frame([1, 500], [0, 0], [3, 500]), min_finished=10)

    assert pd.isna(result["stall_rate"].iloc[0])
    assert result["stall_rate"].iloc[1] == pytest.approx(0.5)


def test_missing_ratings_column_is_an_error() -> None:
    with pytest.raises(KeyError, match="ratings_count"):
        completion_measures(pd.DataFrame({"to_read": [1], "currently_reading": [1]}))
