from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from novel_popularity.analysis import (
    CVParams,
    author_bootstrap,
    birth_year,
    covariate_table,
    estimate,
    grouped_folds,
    percentile_interval,
    ridge_path,
)
from novel_popularity.analysis.features import MEASURES

PARAMS = CVParams(n_folds=5, n_repeats=2, n_inner_folds=3, alphas=(0.1, 1.0, 10.0, 100.0))


def test_a_group_never_spans_two_folds() -> None:
    groups = np.repeat(np.arange(20), np.arange(1, 21))
    folds = grouped_folds(groups, 4, np.random.default_rng(0))
    for group in np.unique(groups):
        assert len(np.unique(folds[groups == group])) == 1
    assert sorted(np.unique(folds)) == [0, 1, 2, 3]


def test_light_ridge_recovers_a_linear_relation() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(50, 3))
    y = 2.0 + x @ np.array([1.0, -2.0, 0.5])
    predictions = ridge_path(x, y, x[:5], [1e-8])[0]
    assert predictions == pytest.approx(y[:5])


def _data(seed: int) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = 300
    groups = rng.integers(0, 60, size=n)
    covariates = rng.normal(size=(n, 2))
    features = {"a": rng.normal(size=(n, 3)), "b": rng.normal(size=(n, 3))}
    y = covariates[:, 0] + features["a"][:, 0] + 0.5 * rng.normal(size=n)
    return covariates, features, y, groups


def test_only_the_measure_that_drives_the_outcome_improves_prediction() -> None:
    result = estimate(*_data(0), PARAMS, seed=1)
    assert result["single:a"] > 0.2
    assert abs(result["single:b"]) < 0.02
    assert result["unique:a"] > 0.2
    assert result["single:a-b"] == pytest.approx(result["single:a"] - result["single:b"])
    assert estimate(*_data(0), PARAMS, seed=1) == result


def test_the_penalty_chosen_in_every_fold_is_recorded_without_changing_the_estimate() -> None:
    chosen: list[dict[str, object]] = []
    result = estimate(*_data(0), PARAMS, seed=1, chosen_alphas=chosen)
    assert result == estimate(*_data(0), PARAMS, seed=1)
    table = pd.DataFrame(chosen)
    assert set(table["features"]) == {"covariates", "a", "b", "a+b"}
    assert not table.duplicated(["features", "repeat", "fold"]).any()
    assert len(table) == 4 * PARAMS.n_repeats * PARAMS.n_folds
    assert table["alpha"].isin(PARAMS.alphas).all()


def test_the_bootstrap_interval_covers_the_driving_effect_and_excludes_zero() -> None:
    draws = author_bootstrap(*_data(0), PARAMS, n_boot=20, seed=2)
    assert len(draws) == 20
    interval = percentile_interval(draws)
    assert interval["lower"].to_numpy(np.float64)[interval.index.get_loc("single:a")] > 0


def test_birth_years_from_gutenberg_author_entries() -> None:
    assert birth_year("Dickens, Charles, 1812-1870") == 1812
    assert birth_year("Defoe, Daniel, 1661?-1731") == 1661
    assert np.isnan(birth_year("Le Feuvre, Amy, -1929"))
    assert np.isnan(birth_year("Apuleius"))


def test_covariates_fill_a_missing_birth_year_with_the_mean_and_flag_it() -> None:
    books = pd.DataFrame(
        {
            "author": ["A, B, 1800-1850", "C, D, 1900-1950", "Apuleius"],
            "n_chars": [100, 1000, 10000],
            "genre": ["fiction", None, "fiction"],
            **{f"{m}_{s}": [1.0, 2.0, 3.0] for m in MEASURES for s in ("mean", "sd")},
        }
    )
    table = covariate_table(books)
    assert table["birth_year"].tolist() == [1800.0, 1900.0, 1850.0]
    assert table["birth_year_missing"].tolist() == [0.0, 0.0, 1.0]
    assert table["genre_none"].tolist() == [0.0, 1.0, 0.0]
