"""Behaviour of the rating shrinkage, against data whose truth is known."""

from __future__ import annotations

import numpy as np
import pytest

from novel_popularity.shrinkage import (
    Components,
    reliability,
    shrink,
    variance_components,
)

WITHIN = 1.2
BETWEEN = 0.16


def simulate(n_books: int = 6_000, seed: int = 11) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Books with known true means, observed with a count-dependent error.

    Counts are heavy-tailed, as they are in the corpus: a quarter of those books
    have seven ratings or fewer and the median is forty-one, while the top runs
    into the millions. The shape matters to the estimator rather than being
    cosmetic — the within-book variance is identified by the extra spread among
    thinly rated books, so a sample without small counts has nothing to fit it
    with. ``spread`` shrinks that range for the test that pins the limitation.
    """
    rng = np.random.default_rng(seed)
    truth = 3.7 + rng.normal(scale=np.sqrt(BETWEEN), size=n_books)
    count = np.clip(np.exp(rng.normal(3.0, 2.0, size=n_books)), 1.0, 3e6)
    observed = truth + rng.normal(scale=np.sqrt(WITHIN / count), size=n_books)
    return truth, observed, count


class TestVarianceComponents:
    def test_both_components_are_recovered(self) -> None:
        _, observed, count = simulate()
        fitted = variance_components(observed, count)
        assert fitted.within == pytest.approx(WITHIN, rel=0.2)
        assert fitted.between == pytest.approx(BETWEEN, rel=0.2)
        assert fitted.population_mean == pytest.approx(3.7, abs=0.02)

    def test_the_pseudo_count_is_the_ratio(self) -> None:
        components = Components(within=1.2, between=0.16, population_mean=3.7)
        assert components.pseudo_count == pytest.approx(7.5)

    def test_identification_needs_counts_of_the_order_of_m(self) -> None:
        """The condition is not "some counts are small" but "some are small
        relative to m".

        The sampling term is sigma2_within / n, visible only while it is
        comparable to the between-book variance — here at n of order ten. Given
        counts in the thousands it is a rounding error against 0.16, the slope has
        almost no range of 1/n to sit on, and the estimate stops being identified:
        across seeds it wanders by more than its own size, in both directions,
        rather than being biased one way. The between-book variance stays fine
        throughout, since that is the intercept.

        The corpus is on the right side of this — a quarter of its books have
        seven ratings or fewer — but a sample of bestsellers would not be.
        """

        def within_across_seeds(low: float, high: float) -> list[float]:
            fitted = []
            for seed in range(6):
                rng = np.random.default_rng(seed)
                truth = 3.7 + rng.normal(scale=np.sqrt(BETWEEN), size=6_000)
                count = rng.uniform(low, high, size=6_000)
                observed = truth + rng.normal(scale=np.sqrt(WITHIN / count), size=6_000)
                fitted.append(variance_components(observed, count).within)
            return fitted

        ample = np.array(within_across_seeds(1, 40))
        starved = np.array(within_across_seeds(500, 3_000))

        assert ample.std() / ample.mean() < 0.1
        assert np.abs(ample - WITHIN).max() < 0.3 * WITHIN
        assert starved.std() / starved.mean() > 0.3

    def test_too_few_books_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="too few"):
            variance_components(np.array([4.0, 3.0]), np.array([10.0, 20.0]))


class TestShrink:
    def test_shrinking_beats_the_raw_average(self) -> None:
        """The point of the estimator: less error against the truth than the data."""
        truth, observed, count = simulate()
        estimated = shrink(observed, count, variance_components(observed, count))
        assert np.mean((estimated - truth) ** 2) < np.mean((observed - truth) ** 2)

    def test_a_heavily_rated_book_barely_moves(self) -> None:
        components = Components(within=1.2, between=0.16, population_mean=3.7)
        estimated = shrink(np.array([4.5]), np.array([100_000.0]), components)
        assert estimated[0] == pytest.approx(4.5, abs=1e-3)

    def test_a_book_with_one_rating_moves_most_of_the_way(self) -> None:
        components = Components(within=1.2, between=0.16, population_mean=3.7)
        estimated = shrink(np.array([5.0]), np.array([1.0]), components)
        assert 3.7 < estimated[0] < 4.0

    def test_missing_ratings_stay_missing(self) -> None:
        """A book nobody rated must not be handed the population mean as data."""
        components = Components(within=1.2, between=0.16, population_mean=3.7)
        estimated = shrink(np.array([np.nan, 4.0]), np.array([0.0, 50.0]), components)
        assert np.isnan(estimated[0])
        assert np.isfinite(estimated[1])


class TestReliability:
    def test_it_runs_from_nearly_zero_to_nearly_one(self) -> None:
        components = Components(within=1.2, between=0.16, population_mean=3.7)
        weights = reliability(np.array([1.0, 7.5, 100_000.0]), components)
        assert weights[0] < 0.2
        assert weights[1] == pytest.approx(0.5)
        assert weights[2] > 0.999
