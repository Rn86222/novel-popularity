"""Genre is the rival explanation left after the within-author estimate, so the
shape the labels arrive in matters. They are shelf counts, which grow with how
many people shelved a book — that is, with popularity itself — so the one thing
these tests hold fixed is that only proportions ever reach a regression.
"""

import gzip
import json
from pathlib import Path

import pandas as pd
import pytest

from novel_popularity.goodreads.genres import (
    attach_genre_shares,
    genre_column,
    load_genre_shares,
    shares_from_counts,
)


def test_labels_with_punctuation_become_usable_column_names() -> None:
    assert genre_column("history, historical fiction, biography") == (
        "genre_history_historical_fiction_biography"
    )
    assert genre_column("comics, graphic") == "genre_comics_graphic"
    assert genre_column("young-adult") == "genre_young_adult"


class TestSharesFromCounts:
    def test_counts_become_proportions_of_the_book_s_own_total(self) -> None:
        shares = shares_from_counts({"fiction": 150, "romance": 50})
        assert shares == {"genre_fiction": 0.75, "genre_romance": 0.25}

    def test_two_books_with_the_same_mix_agree_whatever_their_popularity(self) -> None:
        # The whole reason shares are used: raw counts would hand the regression
        # a copy of the outcome.
        assert shares_from_counts({"fiction": 3, "romance": 1}) == shares_from_counts(
            {"fiction": 3000, "romance": 1000}
        )

    def test_a_book_nobody_shelved_yields_nothing_rather_than_zeros(self) -> None:
        # Zeros would place unshelved books together at the origin of the genre
        # space, which is a claim about them that the data does not make.
        assert shares_from_counts({}) == {}
        assert shares_from_counts({"fiction": 0}) == {}


def write_genre_file(path: Path, records: list[dict[str, object]]) -> Path:
    with gzip.open(path, "wt") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    return path


@pytest.fixture
def genre_file(tmp_path: Path) -> Path:
    return write_genre_file(
        tmp_path / "genres.json.gz",
        [
            {"book_id": "1", "genres": {"fiction": 90, "romance": 10}},
            {"book_id": "2", "genres": {"fiction": 1, "poetry": 1}},
            {"book_id": "3", "genres": {}},
            {"book_id": "999", "genres": {"fiction": 5}},
        ],
    )


class TestLoadGenreShares:
    def test_only_the_requested_books_come_back(self, genre_file: Path) -> None:
        shares = load_genre_shares(["1", "2"], path=genre_file)
        assert sorted(shares.index) == ["1", "2"]

    def test_a_genre_another_book_has_is_zero_not_missing(self, genre_file: Path) -> None:
        shares = load_genre_shares(["1", "2"], path=genre_file)
        assert shares.loc["1", "genre_poetry"] == 0.0

    def test_every_row_sums_to_one(self, genre_file: Path) -> None:
        shares = load_genre_shares(["1", "2"], path=genre_file)
        assert shares.sum(axis=1).tolist() == pytest.approx([1.0, 1.0])

    def test_an_unshelved_book_gets_no_row(self, genre_file: Path) -> None:
        assert "3" not in load_genre_shares(["1", "3"], path=genre_file).index


class TestAttachGenreShares:
    def test_books_without_shelvings_keep_their_row_with_missing_values(
        self, genre_file: Path
    ) -> None:
        # Dropping them here would quietly shrink the sample a genre-controlled
        # estimate rests on, without the caller ever seeing by how much.
        frame = pd.DataFrame({"primary_book_id": ["1", "3"], "x": [10.0, 20.0]})
        joined, columns = attach_genre_shares(frame, path=genre_file)
        assert len(joined) == 2
        assert joined.loc[1, columns].isna().all()

    def test_the_shares_land_on_the_right_rows(self, genre_file: Path) -> None:
        frame = pd.DataFrame({"primary_book_id": ["2", "1"], "x": [1.0, 2.0]})
        joined, _ = attach_genre_shares(frame, path=genre_file)
        assert joined.loc[0, "genre_poetry"] == pytest.approx(0.5)
        assert joined.loc[1, "genre_romance"] == pytest.approx(0.1)

    def test_numeric_book_ids_still_match(self, genre_file: Path) -> None:
        # The dump keys books as strings; a parquet column holds them as ints.
        frame = pd.DataFrame({"primary_book_id": [1, 2], "x": [1.0, 2.0]})
        joined, _ = attach_genre_shares(frame, path=genre_file)
        assert joined["genre_fiction"].tolist() == pytest.approx([0.9, 0.5])
