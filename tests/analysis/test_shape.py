from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from novel_popularity.analysis import (
    MEASURES,
    ShapeParams,
    book_features,
    book_rng,
    shape_features,
    spearman_brown,
)
from novel_popularity.analysis.shape import bin_means, raw_shape, standardise


def test_a_series_with_no_spread_is_refused() -> None:
    with pytest.raises(ValueError, match="no spread"):
        standardise(np.ones(5))


def test_an_empty_bin_is_interpolated_and_an_empty_end_copies_its_neighbour() -> None:
    means = bin_means(np.array([1.0, 3.0, 5.0]), np.array([1, 1, 3]), 5)
    assert means.tolist() == [2.0, 2.0, 3.5, 5.0, 5.0]


def test_a_zigzag_reverses_at_every_bin() -> None:
    means = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    small = raw_shape(means, ShapeParams(7, 1, 0.5, 1))
    assert (small.reversals, small.reversal_size) == (4.0, 1.0)
    assert small.swing == pytest.approx(3 / 7)
    large = raw_shape(means, ShapeParams(7, 1, 1.5, 1))
    assert (large.reversals, large.reversal_size) == (0.0, 0.0)


def test_a_trend_swings_more_than_its_shuffles() -> None:
    positions = (np.arange(400) + 0.5) / 400
    shape = shape_features(positions, positions, ShapeParams(10, 3, 0.1, 50), book_rng(1, 2))
    assert shape.swing > 0.8


def test_shuffled_noise_swings_about_as_much_as_its_shuffles() -> None:
    rng = np.random.default_rng(0)
    positions = (np.arange(200) + 0.5) / 200
    swings = [
        shape_features(rng.normal(size=200), positions, ShapeParams(10, 3, 0.1, 50), rng).swing
        for _ in range(200)
    ]
    assert abs(np.mean(swings)) < 0.01


def test_spearman_brown() -> None:
    assert spearman_brown(0.5) == pytest.approx(2 / 3)


def test_every_measure_gets_three_features() -> None:
    rng = np.random.default_rng(3)
    sentences = pd.DataFrame(
        {
            "tau": (np.arange(60) + 0.5) / 60,
            "n_tokens": rng.integers(3, 40, size=60),
            **{m: rng.normal(size=60) for m in MEASURES},
        }
    )
    features = book_features(sentences, ShapeParams(6, 1, 0.1, 5), book_rng(5, 9))
    assert len(features) == 3 * len(MEASURES)
    assert all(np.isfinite(v) for v in features.values())
