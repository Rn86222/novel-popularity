"""Behaviour of the position profile and the basis it is projected onto."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from novel_popularity.features.profile import (
    EDGE_TRIM,
    N_BASIS,
    coarse_share_profile,
    coefficient_function,
    project,
    spline_basis,
)

Series = npt.NDArray[np.float64]


def _late_long_range(n: int = 200_000, seed: int = 7) -> Series:
    """White noise throughout, with a slow swell added over the second half.

    The marginal spread is nearly the same on both sides; what differs is the
    timescale the variation sits on, which is the thing the profile claims to
    read.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    swell = np.where(t > n / 2, np.sin(2 * np.pi * t / 2_048), 0.0)
    return rng.standard_normal(n) + 2.0 * swell


def test_profile_rises_when_long_range_variation_arrives_late() -> None:
    profile = coarse_share_profile(_late_long_range())
    half = profile.shape[0] // 2
    assert profile[half:].mean() > 2 * profile[:half].mean()


def test_profile_is_flat_for_a_homogeneous_series() -> None:
    rng = np.random.default_rng(11)
    profile = coarse_share_profile(rng.standard_normal(200_000))
    half = profile.shape[0] // 2
    assert profile[:half].mean() == pytest.approx(profile[half:].mean(), rel=0.35)


def test_profile_is_scaled_by_the_book_and_not_by_its_variance() -> None:
    """Doubling every surprisal value must not move the profile.

    Raw wavelet energy is variance, and variance already has a known relation to
    popularity, so a profile that moved with it would restate that result.
    """
    series = _late_long_range()
    assert coarse_share_profile(2.0 * series) == pytest.approx(
        coarse_share_profile(series), rel=1e-9
    )


def test_profile_trims_both_edges() -> None:
    profile = coarse_share_profile(_late_long_range())
    assert profile.shape[0] == 100 - 2 * round(EDGE_TRIM * 100)
    assert profile.mean() == pytest.approx(1.0)


def test_a_series_too_short_for_the_grid_yields_nothing() -> None:
    assert coarse_share_profile(np.zeros(100)).size == 0


class TestSplineBasis:
    def test_basis_functions_sum_to_one_everywhere(self) -> None:
        basis = spline_basis(90)
        assert basis.shape == (90, N_BASIS)
        assert basis.sum(axis=1) == pytest.approx(np.ones(90))

    def test_a_straight_profile_is_reconstructed_exactly(self) -> None:
        basis = spline_basis(90)
        ramp = np.linspace(0.5, 1.5, 90)
        rebuilt = coefficient_function(project(ramp[None, :], basis)[0], basis)
        assert rebuilt == pytest.approx(ramp, abs=1e-9)

    def test_too_few_basis_functions_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="too few"):
            spline_basis(90, n_basis=3, degree=3)

    def test_a_profile_of_the_wrong_length_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="points"):
            project(np.ones((2, 50)), spline_basis(90))

    def test_wrong_weight_count_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="weights"):
            coefficient_function(np.ones(3), spline_basis(90))
