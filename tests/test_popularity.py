"""The seams a substitute dataset comes in through.

Every one of these covers something that was wrong when the seams were written
and was found by reading rather than by running: a missing column accepted and
turned into a bare KeyError several stages later, a cached draw handed to a run
that asked for a different corpus, an error message listing every requirement
instead of the ones that were absent.
"""

from pathlib import Path

import pandas as pd
import pytest

from novel_popularity.pipeline import _reject_mismatched_cache
from novel_popularity.popularity import COUNT_COLUMN, GROUP_COLUMN, RATING_COLUMN, Attached


def sample(**columns: object) -> pd.DataFrame:
    return pd.DataFrame({"gutenberg_id": [1, 2], **columns})


class TestAttached:
    """A collection that carries its own outcome and needs no join."""

    def test_a_count_and_a_group_are_enough(self) -> None:
        frame = sample(**{COUNT_COLUMN: [10, 20], GROUP_COLUMN: [1, 2]})
        assert Attached("x").attach(frame).equals(frame)

    def test_a_rating_without_a_count_is_refused(self) -> None:
        # Shrinkage weighs each average by the count behind it, so a rating on
        # its own builds neither outcome. This used to pass and fail later.
        with pytest.raises(ValueError, match=COUNT_COLUMN):
            Attached("x").attach(sample(**{RATING_COLUMN: [4.0, 3.0], GROUP_COLUMN: [1, 2]}))

    def test_a_count_without_a_group_is_refused(self) -> None:
        with pytest.raises(ValueError, match=GROUP_COLUMN):
            Attached("x").attach(sample(**{COUNT_COLUMN: [10, 20]}))

    def test_the_message_names_the_columns_that_are_there(self) -> None:
        with pytest.raises(ValueError, match="gutenberg_id"):
            Attached("x").attach(sample())

    def test_a_rating_is_kept_when_it_comes_with_a_count(self) -> None:
        frame = sample(**{COUNT_COLUMN: [10, 20], RATING_COLUMN: [4.0, 3.0], GROUP_COLUMN: [1, 2]})
        assert RATING_COLUMN in Attached("x").attach(frame).columns

    def test_the_label_is_the_one_it_was_given(self) -> None:
        assert Attached("aozora-2026-08").label == "aozora-2026-08"


class Fake:
    def __init__(self, label: str) -> None:
        self.label = label


class TestCacheRejection:
    """``pilot_corpus.parquet`` is keyed by filename, so its provenance is checked.

    Without this a second run asking for a different corpus is handed the first
    one and told nothing, which the labels printed at startup actively disguise.
    """

    @staticmethod
    def cached(corpus: str, popularity: str) -> pd.DataFrame:
        return pd.DataFrame({"corpus_label": [corpus], "popularity_source": [popularity]})

    def check(self, cached: pd.DataFrame, corpus: str, popularity: str) -> None:
        _reject_mismatched_cache(cached, Path("c.parquet"), Fake(corpus), Fake(popularity))  # type: ignore[arg-type]

    def test_matching_labels_pass(self) -> None:
        self.check(self.cached("gutenberg@a", "goodreads"), "gutenberg@a", "goodreads")

    def test_a_different_corpus_is_refused(self) -> None:
        with pytest.raises(ValueError, match="corpus_label"):
            self.check(self.cached("gutenberg@a", "goodreads"), "aozora@1", "goodreads")

    def test_a_different_outcome_is_refused(self) -> None:
        with pytest.raises(ValueError, match="popularity_source"):
            self.check(self.cached("gutenberg@a", "goodreads"), "gutenberg@a", "views")

    def test_the_same_corpus_at_another_revision_is_refused(self) -> None:
        with pytest.raises(ValueError, match="corpus_label"):
            self.check(self.cached("gutenberg@a", "goodreads"), "gutenberg@b", "goodreads")

    def test_a_draw_written_before_the_labels_existed_is_refused(self) -> None:
        with pytest.raises(ValueError, match="corpus_label"):
            self.check(pd.DataFrame({"gutenberg_id": [1]}), "gutenberg@a", "goodreads")

    def test_the_message_says_what_to_do_about_it(self) -> None:
        with pytest.raises(ValueError, match="force"):
            self.check(self.cached("gutenberg@a", "goodreads"), "aozora@1", "goodreads")
