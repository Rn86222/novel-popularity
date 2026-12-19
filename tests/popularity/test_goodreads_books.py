import pandas as pd
import pytest

from novel_popularity.popularity.goodreads.books import (
    _plausible_year,
    aggregate_to_works,
    work_row,
)


@pytest.mark.parametrize("year", [32767, 22014, -2600, 9999, None])
def test_sentinel_and_impossible_years_become_missing(year: int | None) -> None:
    # 32767 is the maximum of a signed 16-bit integer, not a date.
    assert _plausible_year(year) is None


def make_editions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "book_id": ["b1", "b2", "b3"],
            "work_id": ["w1", "w1", "w2"],
            "title": ["Emma", "Emma (reissue)", "Persuasion"],
            "title_without_series": ["Emma", "Emma", "Persuasion"],
            "language_code": ["eng"] * 3,
            "author_id": ["a1"] * 3,
            "isbn": ["i1", "i2", "i3"],
            "ratings_count": [1000, 200, 50],
            "num_pages": [300, 320, 250],
        }
    )


def test_ratings_cover_every_edition_of_the_work() -> None:
    row = work_row(
        {"work_id": "w1", "ratings_count": "126", "ratings_sum": "457", "books_count": "83"}
    )
    assert row["ratings_count"] == 126
    assert row["average_rating"] == pytest.approx(457 / 126)
    assert row["n_editions"] == 83


def test_a_work_without_ratings_has_no_average() -> None:
    assert (
        work_row({"work_id": "w1", "ratings_count": "0", "ratings_sum": "0"})["average_rating"]
        is None
    )


def test_a_work_is_represented_by_its_most_rated_edition() -> None:
    works = aggregate_to_works(make_editions()).set_index("work_id")
    assert works.loc["w1", "primary_book_id"] == "b1"
