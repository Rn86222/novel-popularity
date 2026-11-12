"""The predictive comparison replaces forty separate tests with one number, so
that number has to be trustworthy. What can silently inflate it is authorship:
a third of this corpus is authors with several works, and a split that puts one
author on both sides lets the model recognise the author instead of reading the
book. These tests are built on data where the right answer is known by
construction.
"""

from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

from novel_popularity.prediction import compare_feature_sets, grouped_folds


class TestGroupedFolds:
    def test_no_group_is_split_across_folds(self) -> None:
        groups = np.repeat(np.arange(20), 5)
        folds = grouped_folds(groups, n_folds=5, seed=0)
        for fold in folds:
            for other in folds:
                if fold is other:
                    continue
                assert not set(groups[fold]) & set(groups[other])

    def test_every_row_lands_in_exactly_one_fold(self) -> None:
        groups = np.repeat(np.arange(20), 5)
        folds = grouped_folds(groups, n_folds=5, seed=0)
        assert sorted(np.concatenate(folds)) == list(range(100))

    def test_a_huge_group_does_not_also_collect_the_stragglers(self) -> None:
        # One author with fifty books is real, and a group cannot be split, so
        # its fold is large by necessity. What is avoidable is piling more on
        # top of it, which dealing groups in arrival order would do.
        groups = np.concatenate([np.zeros(50, dtype=np.int64), np.arange(1, 51)])
        sizes = sorted(len(f) for f in grouped_folds(groups, n_folds=5, seed=0))
        assert sizes[-1] <= 52, "the crowded fold took on more than a token extra"
        assert sizes[-2] - sizes[0] <= 2, "the remaining folds should come out even"

    def test_the_same_seed_gives_the_same_split(self) -> None:
        groups = np.repeat(np.arange(20), 5)
        first = grouped_folds(groups, n_folds=5, seed=7)
        second = grouped_folds(groups, n_folds=5, seed=7)
        assert all(np.array_equal(a, b) for a, b in zip(first, second, strict=True))

    def test_too_few_groups_is_an_error_rather_than_an_empty_fold(self) -> None:
        with pytest.raises(ValueError, match="cannot fill"):
            grouped_folds(np.arange(3), n_folds=5, seed=0)


def make_frame(n_authors: int = 60, per_author: int = 4, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    author = np.repeat(np.arange(n_authors), per_author)
    n = author.shape[0]
    author_effect = rng.normal(size=n_authors)[author]
    signal = rng.normal(size=n)
    return pd.DataFrame(
        {
            "author_id": author,
            "meta": author_effect + rng.normal(scale=0.3, size=n),
            "signal": signal,
            "noise": rng.normal(size=n),
            # Carries author identity but nothing else: the trap the grouping exists for.
            "author_trace": author_effect + rng.normal(scale=0.05, size=n),
            "log_ratings_count": 1.5 * author_effect + 1.0 * signal + rng.normal(scale=0.4, size=n),
        }
    )


def run(
    feature_sets: dict[str, list[str]], *, within_group: bool = False
) -> dict[str, dict[str, float]]:
    """Report keyed by feature set. Returned as plain floats because a DataFrame
    lookup is typed as any scalar pandas can hold, dates included."""
    report = compare_feature_sets(
        make_frame(), feature_sets, n_folds=4, seed=0, n_bootstrap=200, within_group=within_group
    )
    return {
        str(name): {str(k): float(v) for k, v in row.items()}
        for name, row in report.set_index("feature_set").astype(float).iterrows()
    }


class TestCompareFeatureSets:
    SETS: ClassVar[dict[str, list[str]]] = {
        "metadata": ["meta"],
        "metadata+signal": ["meta", "signal"],
        "metadata+noise": ["meta", "noise"],
    }

    @pytest.fixture(scope="class")
    @classmethod
    def report(cls) -> dict[str, dict[str, float]]:
        return run(dict(cls.SETS))

    def test_a_feature_that_carries_signal_beats_the_baseline(
        self, report: dict[str, dict[str, float]]
    ) -> None:
        assert report["metadata+signal"]["gain_over_baseline"] > 0.05
        assert report["metadata+signal"]["gain_ci_low"] > 0

    def test_a_feature_that_carries_nothing_does_not(
        self, report: dict[str, dict[str, float]]
    ) -> None:
        # The interval has to admit zero: a method that calls pure noise an
        # improvement would call anything an improvement.
        assert report["metadata+noise"]["gain_ci_low"] < 0
        assert abs(report["metadata+noise"]["gain_over_baseline"]) < 0.05

    def test_the_baseline_is_scored_against_itself_as_zero(
        self, report: dict[str, dict[str, float]]
    ) -> None:
        assert report["metadata"]["gain_over_baseline"] == pytest.approx(0.0)

    def test_a_feature_that_is_only_author_identity_does_not_count_as_a_gain(self) -> None:
        # Grouping by author is what makes this true. Under a row-wise split the
        # same column would look like a large improvement, because the model
        # meets the author again in the test set.
        report = run({"metadata": ["meta"], "metadata+author_trace": ["meta", "author_trace"]})
        assert report["metadata+author_trace"]["gain_ci_low"] < 0

    def test_missing_columns_are_named_rather_than_dropped(self) -> None:
        with pytest.raises(KeyError, match="absent"):
            compare_feature_sets(make_frame(), {"metadata": ["meta"], "x": ["absent"]})


class TestWithinGroupPrediction:
    """Centring on the group mean changes the question from which books are read
    to which of one author's books is read. The associations were found to sit
    there, so the predictive comparison has to be able to ask it.
    """

    def test_a_feature_that_only_separates_groups_stops_helping(self) -> None:
        # "meta" is the group effect plus noise. Once every column is centred on
        # its group, there is nothing left in it to predict with.
        report = run({"nothing": ["noise"], "metadata": ["meta"]}, within_group=True)
        assert report["metadata"]["r_squared"] < 0.05

    def test_a_feature_that_separates_books_within_a_group_still_helps(self) -> None:
        report = run(
            {"metadata": ["meta"], "metadata+signal": ["meta", "signal"]}, within_group=True
        )
        assert report["metadata+signal"]["gain_over_baseline"] > 0.05
        assert report["metadata+signal"]["gain_ci_low"] > 0

    def test_single_member_groups_are_dropped(self) -> None:
        # They carry no within variation; kept in, they would contribute rows of
        # zeros to both sides and inflate the fit.
        frame = make_frame(n_authors=60, per_author=4)
        singles = frame.drop_duplicates("author_id").assign(
            author_id=lambda f: f["author_id"] + 1000
        )
        report = compare_feature_sets(
            pd.concat([frame, singles]),
            {"metadata": ["meta"]},
            n_folds=4,
            seed=0,
            n_bootstrap=100,
            within_group=True,
        )
        assert report.iloc[0]["n_books"] == len(frame)


class TestFoldColumn:
    """Folds by one column, interval by another: GECO keeps neighbouring screens of
    text in one fold but resamples single screens."""

    @staticmethod
    def _frame() -> pd.DataFrame:
        rng = np.random.default_rng(0)
        n = 400
        x = rng.standard_normal(n)
        return pd.DataFrame(
            {
                "x": x,
                "y": x + rng.standard_normal(n),
                "trial": np.arange(n) // 4,
                "block": np.arange(n) // 40,
            }
        )

    def test_a_real_predictor_is_detected(self) -> None:
        report = compare_feature_sets(
            self._frame().assign(none=0.0),
            {"base": ["none"], "x": ["none", "x"]},
            outcome="y",
            group_column="trial",
            fold_column="block",
            n_folds=10,
            baseline="base",
            n_bootstrap=200,
        ).set_index("feature_set")
        assert report["gain_ci_low"].to_dict()["x"] > 0.3

    def test_a_group_split_across_fold_values_is_refused(self) -> None:
        frame = self._frame().assign(block=np.arange(400) % 10)
        with pytest.raises(ValueError, match="spans several values"):
            compare_feature_sets(
                frame,
                {"base": ["x"]},
                outcome="y",
                group_column="trial",
                fold_column="block",
                n_folds=10,
                baseline="base",
            )
