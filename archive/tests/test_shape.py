"""Behaviour of the shape diagnostics: a hill must not be reported as a line."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from novel_popularity.analysis import binned_shape, curvature_test, effect_by_ratings_floor

CONTROLS = ("control",)


def _frame(outcome: np.ndarray, feature: np.ndarray, control: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"feature": feature, "outcome": outcome, "control": control})


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(20260819)


def test_curvature_test_finds_a_hill(rng: np.random.Generator) -> None:
    """An inverted-U is exactly what a single coefficient cannot express."""
    feature = rng.normal(size=4_000)
    outcome = -(feature**2) + rng.normal(scale=0.5, size=4_000)
    result = curvature_test(
        _frame(outcome, feature, rng.normal(size=4_000)), "feature", "outcome", CONTROLS
    )

    assert result["quadratic"] < 0
    assert result["p_quadratic"] < 1e-10


def test_curvature_test_leaves_a_line_alone(rng: np.random.Generator) -> None:
    feature = rng.normal(size=4_000)
    outcome = 2.0 * feature + rng.normal(scale=0.5, size=4_000)
    result = curvature_test(
        _frame(outcome, feature, rng.normal(size=4_000)), "feature", "outcome", CONTROLS
    )

    assert result["linear"] == pytest.approx(2.0, abs=0.1)
    assert result["p_quadratic"] > 0.01


def test_binned_shape_traces_the_hill(rng: np.random.Generator) -> None:
    """The middle bins must sit above both ends, which is the whole point."""
    feature = rng.normal(size=4_000)
    outcome = -(feature**2) + rng.normal(scale=0.5, size=4_000)
    shape = binned_shape(
        _frame(outcome, feature, rng.normal(size=4_000)), "feature", "outcome", CONTROLS, n_bins=10
    )

    assert len(shape) == 10
    assert shape["n"].sum() == 4_000
    middle = shape["outcome_mean"].iloc[4:6].mean()
    assert middle > shape["outcome_mean"].iloc[0]
    assert middle > shape["outcome_mean"].iloc[-1]


def test_binned_shape_removes_the_control(rng: np.random.Generator) -> None:
    """A relation carried entirely by a control must not survive as the feature's."""
    control = rng.normal(size=4_000)
    feature = control + rng.normal(scale=0.1, size=4_000)
    outcome = 3.0 * control + rng.normal(scale=0.5, size=4_000)
    shape = binned_shape(_frame(outcome, feature, control), "feature", "outcome", CONTROLS)

    assert abs(shape["outcome_mean"].iloc[-1] - shape["outcome_mean"].iloc[0]) < 0.2


def test_binned_shape_rejects_too_few_rows() -> None:
    frame = pd.DataFrame(
        {"feature": [1.0, 2.0, 3.0], "outcome": [1.0, 2.0, 3.0], "control": [1.0, 2.0, 3.0]}
    )
    with pytest.raises(ValueError, match="too few"):
        binned_shape(frame, "feature", "outcome", CONTROLS, n_bins=10)


class TestEffectByRatingsFloor:
    """A sweep over the minimum rating count, which separates two readings of
    the bottom of the outcome: unread, or absent from the catalogue."""

    def _frame(self, rng: np.random.Generator, *, only_in_tail: bool) -> pd.DataFrame:
        """A feature that either acts everywhere or only among barely-rated books."""
        n = 3_000
        # Skewed low so that the barely-rated tail is a quarter of the sample:
        # an effect confined to a handful of books is not detectable at any floor.
        ratings = rng.integers(0, 40, size=n)
        feature = rng.normal(size=n)
        thin = ratings < 10
        effect = np.where(thin, 1.0, 0.0) if only_in_tail else np.ones(n)
        outcome = np.log1p(ratings) - 2.0 * effect * feature + rng.normal(scale=0.5, size=n)
        return pd.DataFrame(
            {
                "feature": feature,
                "log_ratings_count": outcome,
                "ratings_count": ratings,
                "control": rng.normal(size=n),
            }
        )

    def test_an_effect_present_throughout_survives_the_floor(
        self, rng: np.random.Generator
    ) -> None:
        swept = effect_by_ratings_floor(
            self._frame(rng, only_in_tail=False),
            "feature",
            controls=("control",),
            floors=(0, 20),
        )
        assert (swept["p"] < 1e-6).all()
        assert swept["coefficient"].max() < 0

    def test_an_effect_confined_to_the_tail_disappears(self, rng: np.random.Generator) -> None:
        swept = effect_by_ratings_floor(
            self._frame(rng, only_in_tail=True),
            "feature",
            controls=("control",),
            floors=(0, 20),
        )
        assert swept["p"].iloc[0] < 1e-6
        assert swept["p"].iloc[-1] > 0.05

    def test_the_sample_shrinks_as_the_floor_rises(self, rng: np.random.Generator) -> None:
        swept = effect_by_ratings_floor(
            self._frame(rng, only_in_tail=False),
            "feature",
            controls=("control",),
            floors=(0, 10, 20),
        )
        assert swept["n"].is_monotonic_decreasing
