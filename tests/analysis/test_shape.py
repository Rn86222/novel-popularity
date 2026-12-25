from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from novel_popularity.analysis import (
    MEASURES,
    ShapeParams,
    book_features,
    book_rng,
    reliability_interval,
    shape_features,
    spearman_brown,
    split_halves,
)
from novel_popularity.analysis.shape import (
    Series,
    paragraph_means,
    reversal_points,
    reversals,
    smooth,
    speed_trend,
    standardise,
    too_short,
    window_bounds,
    window_means,
)


def params(**overrides: int) -> ShapeParams:
    defaults = {
        "volatility_chunk_words": 100,
        "speed_chunk_words": 50,
        "n_parts": 5,
        "n_windows": 20,
        "window_words": 200,
        "smoothing_width": 3,
        "min_trend_length": 3,
        "n_permutations": 20,
    }
    return ShapeParams(**{**defaults, **overrides})


def series(n: int, span_words: int = 2_000, sentences_per_paragraph: int = 4) -> Series:
    positions = (np.arange(n) + 0.5) / n
    paragraphs = np.arange(n) // sentences_per_paragraph
    return Series.of(positions, paragraphs, span_words, params())


def test_a_series_with_no_spread_is_refused() -> None:
    with pytest.raises(ValueError, match="no spread"):
        standardise(np.ones(5))


def test_windows_of_one_size_span_the_text_evenly() -> None:
    assert window_bounds(5, 0.2)[:, 0] == pytest.approx([0.0, 0.2, 0.4, 0.6, 0.8])
    assert window_bounds(3, 0.5)[:, 1] == pytest.approx([0.5, 0.75, 1.0])
    with pytest.raises(ValueError, match="shorter than the text"):
        window_bounds(3, 1.0)


def test_window_means_average_the_values_inside_and_fill_empty_windows() -> None:
    positions = np.array([0.05, 0.15, 0.85, 0.95])
    means = window_means(np.array([1.0, 3.0, 5.0, 7.0]), positions, window_bounds(5, 0.2))
    assert means.tolist() == [2.0, 3.0, 4.0, 5.0, 6.0]


def test_smoothing_averages_the_points_that_exist_at_the_ends() -> None:
    assert smooth(np.array([0.0, 3.0, 6.0, 0.0]), 3).tolist() == [1.5, 3.0, 3.0, 3.0]


def test_a_rise_and_fall_reverses_at_its_peak() -> None:
    rise = np.arange(1.0, 11.0)
    assert reversal_points(np.concatenate([rise, rise[::-1][1:]]), 3) == [9]


def test_two_waves_reverse_at_both_peaks_and_the_trough_between() -> None:
    up, down = np.linspace(1, 5, 10), np.linspace(5, 1, 10)[1:]
    waves = np.concatenate([up, down, up[1:], down])
    assert reversal_points(waves, 3) == [9, 18, 27]


def test_a_trend_no_longer_than_the_minimum_is_not_a_reversal() -> None:
    peak = np.array([1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0])
    assert reversal_points(peak, 3) == [3]
    assert reversal_points(peak, 5) == []


def test_reversal_size_runs_through_the_ends_of_the_series() -> None:
    rise = np.arange(1.0, 11.0)
    count, size = reversals(np.concatenate([rise, rise[::-1][1:]]), params(smoothing_width=1))
    # From 1 up to 10 at the peak and back to 1 at the end.
    assert (count, size) == (1.0, 9.0)


def test_even_steps_have_no_speed_trend() -> None:
    assert speed_trend(np.arange(0.0, 21.0), 5) == pytest.approx(0.0)


def test_changes_that_grow_through_the_book_have_a_rising_speed_trend() -> None:
    accelerating = np.cumsum(np.repeat([1.0, 2.0, 3.0, 4.0, 5.0], 4))
    assert speed_trend(np.concatenate([[0.0], accelerating]), 5) == pytest.approx(1.0)


def test_paragraph_means_follow_text_order() -> None:
    values = np.array([1.0, 3.0, 5.0, 6.0, 7.0])
    assert paragraph_means(values, np.array([2, 2, 5, 5, 9])).tolist() == [2.0, 5.5, 7.0]


def test_a_steady_rise_has_no_volatility_beyond_its_shuffles() -> None:
    positions = (np.arange(400) + 0.5) / 400
    shape = shape_features(positions, series(400), params(), book_rng(1, 2))
    assert shape.volatility < 0
    assert shape.swing > 0.5


def test_a_book_too_short_for_a_window_or_the_chunks_has_no_shape() -> None:
    assert too_short(200, params())
    assert too_short(299, params())
    assert not too_short(2_000, params())


def test_shuffled_noise_swings_about_as_much_as_its_shuffles() -> None:
    rng = np.random.default_rng(0)
    swings = [
        shape_features(rng.normal(size=200), series(200), params(), rng).swing for _ in range(100)
    ]
    assert abs(np.mean(swings)) < 0.03


def test_spearman_brown() -> None:
    assert spearman_brown(0.5) == pytest.approx(2 / 3)


def test_every_measure_gets_five_features() -> None:
    rng = np.random.default_rng(3)
    sentences = pd.DataFrame(
        {
            "tau": (np.arange(120) + 0.5) / 120,
            "paragraph": np.arange(120) // 3,
            "span_words": 2_400,
            "n_tokens": rng.integers(3, 40, size=120),
            **{m: rng.normal(size=120) for m in MEASURES},
        }
    )
    features = book_features(sentences, params(n_permutations=5), book_rng(5, 9))
    assert len(features) == 5 * len(MEASURES)
    assert all(np.isfinite(v) for v in features.values())


def test_identical_halves_are_fully_reliable_within_their_interval() -> None:
    rng = np.random.default_rng(1)
    values = pd.DataFrame({"a_V": rng.normal(size=40), "a_R": rng.normal(size=40)})
    table = reliability_interval(values, values, n_boot=50, level=0.8, seed=2)
    assert table["reliability"].tolist() == pytest.approx([1.0, 1.0])
    assert (table["lower"] <= table["reliability"] + 1e-12).all()


def test_halves_must_cover_the_same_books() -> None:
    halves = pd.DataFrame({"text_id": [1, 2, 1], "half": [1, 1, 2], "a_V": [0.1, 0.2, 0.3]})
    with pytest.raises(ValueError, match="same books"):
        split_halves(halves)
