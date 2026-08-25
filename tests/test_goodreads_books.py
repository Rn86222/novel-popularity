import pandas as pd
import pytest

from novel_popularity.goodreads.books import _plausible_year, aggregate_to_works


@pytest.mark.parametrize("year", [1813, 1929, 2020, -500])
def test_plausible_years_pass_through(year: int) -> None:
    assert _plausible_year(year) == year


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
            "text_reviews_count": [10, 4, 1],
            "average_rating": [4.0, 3.0, 5.0],
            "num_pages": [300, 320, 250],
        }
    )


def test_readership_is_summed_across_editions() -> None:
    works = aggregate_to_works(make_editions()).set_index("work_id")
    assert works.loc["w1", "ratings_count"] == 1200
    assert works.loc["w1", "text_reviews_count"] == 14
    assert works.loc["w1", "n_editions"] == 2


def test_average_rating_is_weighted_by_how_many_rated_each_edition() -> None:
    works = aggregate_to_works(make_editions()).set_index("work_id")
    # A reissue with 200 ratings must not count as much as the printing with
    # 1000: (4.0*1000 + 3.0*200) / 1200.
    assert works.loc["w1", "average_rating"] == pytest.approx((4.0 * 1000 + 3.0 * 200) / 1200)


def test_a_work_is_represented_by_its_most_rated_edition() -> None:
    works = aggregate_to_works(make_editions()).set_index("work_id")
    assert works.loc["w1", "primary_book_id"] == "b1"


def test_editions_without_a_work_are_dropped() -> None:
    editions = make_editions()
    editions.loc[2, "work_id"] = None
    assert set(aggregate_to_works(editions)["work_id"]) == {"w1"}
