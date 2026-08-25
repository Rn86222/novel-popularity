"""UID measures are derived from a claim, so they are tested against what the
claim requires rather than against whatever the code returns. The reference
cases: an even series is even at every scale, an unshuffled sequence of
independent draws is no more uneven than chance, and slow drift shows up only in
the windows wide enough to contain it.
"""

import numpy as np
import numpy.typing as npt
import pytest

from novel_popularity.features.uid import (
    DEFAULT_SCALES,
    block_means,
    convex_cost_excess,
    nonuniformity,
    uid_features,
)

Series = npt.NDArray[np.float64]


def white(n: int = 200_000, seed: int = 0, scale: float = 1.0) -> Series:
    return np.random.default_rng(seed).normal(loc=3.0, scale=scale, size=n)


def drifting(n: int = 200_000, seed: int = 0, period: int = 100_000) -> Series:
    """Independent draws with a slow swell added — unevenness that survives
    averaging, and survives it better the wider the window."""
    rng = np.random.default_rng(seed)
    swell = np.sin(2 * np.pi * np.arange(n) / period)
    return 3.0 + swell + rng.normal(scale=1.0, size=n)


class TestBlockMeans:
    def test_windows_are_consecutive_and_non_overlapping(self) -> None:
        series = np.arange(10, dtype=np.float64)
        assert block_means(series, 5).tolist() == [2.0, 7.0]

    def test_a_trailing_partial_window_is_dropped(self) -> None:
        # Kept, its mean would rest on fewer tokens and be more variable, which
        # the measure would read as unevenness in the book.
        assert block_means(np.arange(11, dtype=np.float64), 5).shape == (2,)

    def test_a_window_wider_than_the_series_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="holds no window"):
            block_means(np.arange(4, dtype=np.float64), 5)


class TestNonuniformity:
    @pytest.mark.parametrize("scale", DEFAULT_SCALES)
    def test_independent_draws_score_as_even_at_every_scale(self, scale: int) -> None:
        # The null the measure divides by. Anything else means the correction is
        # wrong and every book would look organised.
        assert nonuniformity(white(), scale) == pytest.approx(0.0, abs=0.15)

    def test_shuffling_a_book_removes_what_the_measure_reports(self) -> None:
        # The arrangement is the whole of what is being measured: the same values
        # in a different order must score as even.
        series = drifting()
        shuffled = np.random.default_rng(1).permutation(series)
        assert nonuniformity(series, 8_192) > 1.0
        assert nonuniformity(shuffled, 8_192) == pytest.approx(0.0, abs=0.3)

    def test_unevenness_survives_averaging_better_at_wider_windows(self) -> None:
        # Slow drift is what a wide window keeps and a narrow one averages away,
        # so the measure has to rise with scale. It does not go to zero at the
        # narrow end: a swell comparable to the noise already moves 32-token
        # means. What the theory needs is the ordering, not a zero.
        series = drifting()
        values = [nonuniformity(series, scale) for scale in DEFAULT_SCALES]
        assert values == sorted(values), f"not monotone in scale: {values}"

    def test_the_measure_does_not_follow_the_length_of_the_book(self) -> None:
        # The defect that made the multiscale features measure length: same
        # process, different lengths, must give the same answer.
        short, long = white(n=30_000, seed=2), white(n=300_000, seed=2)
        assert nonuniformity(short, 512) == pytest.approx(nonuniformity(long, 512), abs=0.2)

    def test_a_series_with_too_few_windows_is_an_error(self) -> None:
        # Not merely two: a variance across four windows is mostly noise, and
        # independent draws score -1.7 there.
        with pytest.raises(ValueError, match="fewer than"):
            nonuniformity(white(n=2_000), 512)


class TestConvexCostExcess:
    def test_a_perfectly_even_series_costs_nothing_extra(self) -> None:
        assert convex_cost_excess(np.full(1_000, 3.0)) == pytest.approx(0.0)

    def test_spreading_the_same_total_more_unevenly_costs_more(self) -> None:
        even = np.array([3.0, 3.0, 3.0, 3.0])
        uneven = np.array([0.0, 0.0, 6.0, 6.0])
        assert convex_cost_excess(uneven) > convex_cost_excess(even)

    def test_the_penalty_grows_with_the_spread(self) -> None:
        assert convex_cost_excess(white(scale=2.0)) > convex_cost_excess(white(scale=1.0))

    def test_a_cost_that_is_not_convex_is_refused(self) -> None:
        # With an exponent of 1 the measure is identically zero, which would look
        # like every book being perfectly even.
        with pytest.raises(ValueError, match="not convex"):
            convex_cost_excess(white(), exponent=1.0)


class TestUidFeatures:
    def test_every_scale_is_named_in_the_output(self) -> None:
        features = uid_features(white())
        assert set(features) == {"uid_convex_cost"} | {
            f"uid_nonuniformity_{s}" for s in DEFAULT_SCALES
        }

    def test_a_scale_the_book_is_too_short_for_is_missing_not_zero(self) -> None:
        # Zero would read as "perfectly even at this scale", which is a claim the
        # book is too short to support.
        features = uid_features(white(n=20_000))
        assert np.isnan(features["uid_nonuniformity_8192"])
        assert not np.isnan(features["uid_nonuniformity_32"])
