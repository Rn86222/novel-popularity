"""Multiscale features are checked against processes with known scaling.

DFA has textbook answers: 0.5 for uncorrelated noise, ~1.5 for a random walk.
Anything that fails these is not measuring scale.
"""

import numpy as np
import numpy.typing as npt
import pytest

from novel_popularity.features.multiscale import (
    dfa_exponent,
    fluctuation_profile,
    mix_features,
    multiscale_features,
    scale_position_energy,
    wavelet_variance,
)

Series = npt.NDArray[np.float64]

N = 200_000


def white(seed: int = 0, n: int = N) -> Series:
    return np.random.default_rng(seed).standard_normal(n)


def random_walk(seed: int = 0, n: int = N) -> Series:
    return np.cumsum(np.random.default_rng(seed).standard_normal(n))


def slow_oscillation(n: int = N, period: int = 8192) -> Series:
    rng = np.random.default_rng(1)
    t = np.arange(n, dtype=np.float64)
    return np.sin(2 * np.pi * t / period) + 0.5 * rng.standard_normal(n)


class TestDFA:
    def test_uncorrelated_noise_gives_one_half(self) -> None:
        assert dfa_exponent(white()) == pytest.approx(0.5, abs=0.05)

    def test_a_random_walk_gives_about_one_and_a_half(self) -> None:
        assert dfa_exponent(random_walk()) == pytest.approx(1.5, abs=0.1)

    def test_long_range_correlation_lands_between_the_two(self) -> None:
        alpha = dfa_exponent(slow_oscillation())
        assert 0.5 < alpha < 1.5

    def test_shuffling_destroys_the_exponent(self) -> None:
        # Order is the only thing DFA reads; a shuffled walk must look white.
        walk = random_walk()
        shuffled = np.random.default_rng(2).permutation(walk)
        assert dfa_exponent(shuffled) == pytest.approx(0.5, abs=0.05)
        assert dfa_exponent(walk) > 1.0

    def test_fluctuations_grow_with_window_width(self) -> None:
        widths, fluctuations = fluctuation_profile(random_walk())
        assert widths.size >= 4
        assert np.all(np.diff(fluctuations) > 0)

    def test_a_series_too_short_for_the_full_range_is_refused(self) -> None:
        # Previously the range was narrowed to whatever the series could support,
        # which silently made the feature a measure of length. Refusing is what
        # keeps every book comparable.
        assert fluctuation_profile(white(n=5_000))[0].size == 0


class TestWaveletVariance:
    def test_shares_sum_to_one(self) -> None:
        _, shares = wavelet_variance(white(n=32_768))
        assert shares.sum() == pytest.approx(1.0)

    def test_a_slow_oscillation_puts_its_variance_at_coarse_scales(self) -> None:
        widths, shares = wavelet_variance(slow_oscillation(n=32_768, period=4096))
        _, white_shares = wavelet_variance(white(n=32_768))
        coarse = widths >= 64
        assert shares[coarse].sum() > white_shares[coarse].sum()

    def test_white_noise_concentrates_at_the_finest_scale(self) -> None:
        widths, shares = wavelet_variance(white(n=32_768))
        assert widths[int(np.argmax(shares))] <= 4

    def test_the_scale_centroid_tracks_where_variance_sits(self) -> None:
        noisy = multiscale_features(white(n=50_000))["wavelet_scale_centroid"]
        slow = multiscale_features(slow_oscillation(n=50_000, period=4096))[
            "wavelet_scale_centroid"
        ]
        assert slow > noisy


class TestScalePositionEnergy:
    def test_the_grid_has_the_requested_shape(self) -> None:
        grid = scale_position_energy(white(n=50_000), n_scales=16, n_positions=50)
        assert grid.shape == (16, 50)
        assert np.all(grid >= 0)

    def test_it_localises_a_burst_in_position(self) -> None:
        series = white(n=50_000) * 0.1
        series[24_000:26_000] += 8.0
        grid = scale_position_energy(series, n_positions=100)
        energy_by_position = grid.mean(axis=0)
        assert 45 <= int(np.argmax(energy_by_position)) <= 55

    def test_a_series_too_short_to_resolve_returns_nothing(self) -> None:
        assert scale_position_energy(white(n=20), n_scales=24).size == 0


class TestMultiscaleFeatures:
    def test_every_feature_is_produced(self) -> None:
        features = multiscale_features(white(n=50_000))
        for name in [
            "dfa_alpha",
            "dfa_crossover",
            "wavelet_scale_entropy",
            "wavelet_coarse_share",
            "wavelet_scale_centroid",
            "cwt_scale_entropy",
            "cwt_mix_dispersion",
            "cwt_mix_drift",
            "cwt_mix_turnover",
        ]:
            assert name in features
            assert not np.isnan(features[name]), name

    def test_a_correlated_series_is_separated_from_white_noise(self) -> None:
        noisy = multiscale_features(white(n=50_000))
        structured = multiscale_features(slow_oscillation(n=50_000, period=4096))
        assert structured["dfa_alpha"] > noisy["dfa_alpha"]
        assert structured["wavelet_coarse_share"] > noisy["wavelet_coarse_share"]

    def test_a_series_with_a_shifting_scale_mix_is_separated_from_a_steady_one(self) -> None:
        # First half fast oscillation, second half slow: same marginal spread,
        # different organisation. A stationary spectrum cannot tell these apart.
        assert (
            multiscale_features(_shifting_mix())["cwt_mix_dispersion"]
            > multiscale_features(_steady_mix())["cwt_mix_dispersion"]
        )

    def test_dispersion_cannot_see_the_order_of_the_book(self) -> None:
        """Why it is not called non-stationarity, asserted where it is exact.

        A book whose scale mix drifts from beginning to end and the same book
        with its sections shuffled are different objects under any account of
        narrative organisation, and this feature scores them identically. The
        two that replace it do not.
        """
        rng = np.random.default_rng(11)
        grid = rng.gamma(2.0, 1.0, size=(6, 40))
        shuffled = grid[:, rng.permutation(grid.shape[1])]

        assert mix_features(shuffled)["cwt_mix_dispersion"] == pytest.approx(
            mix_features(grid)["cwt_mix_dispersion"], rel=1e-12
        )
        assert mix_features(shuffled)["cwt_mix_drift"] != pytest.approx(
            mix_features(grid)["cwt_mix_drift"], rel=1e-6
        )
        assert mix_features(shuffled)["cwt_mix_turnover"] != pytest.approx(
            mix_features(grid)["cwt_mix_turnover"], rel=1e-6
        )

    def test_drift_separates_a_one_way_change_from_a_churning_one(self) -> None:
        """The quantity the old name promised: end of the book against its start."""
        rng = np.random.default_rng(5)
        t = np.arange(50_000, dtype=np.float64)
        fast = np.sin(2 * np.pi * t / 64)
        slow = np.sin(2 * np.pi * t / 4096)
        noise = 0.2 * rng.standard_normal(50_000)

        one_way = np.where(t < 25_000, fast, slow) + noise
        # The same two textures in the same proportion, alternating in eight
        # blocks instead of one switch. Dispersion is blind to the difference.
        alternating = np.where((t // 6_250) % 2 == 0, fast, slow) + noise

        assert (
            multiscale_features(one_way)["cwt_mix_drift"]
            > multiscale_features(alternating)["cwt_mix_drift"]
        )
        assert (
            multiscale_features(alternating)["cwt_mix_turnover"]
            > multiscale_features(one_way)["cwt_mix_turnover"]
        )


def _shifting_mix() -> np.ndarray:
    """Fast texture for the first half of the book, slow for the second."""
    rng = np.random.default_rng(3)
    t = np.arange(50_000, dtype=np.float64)
    return np.where(
        t < 25_000, np.sin(2 * np.pi * t / 64), np.sin(2 * np.pi * t / 4096)
    ) + 0.2 * rng.standard_normal(50_000)


def _steady_mix() -> np.ndarray:
    rng = np.random.default_rng(3)
    t = np.arange(50_000, dtype=np.float64)
    return np.sin(2 * np.pi * t / 512) + 0.2 * rng.standard_normal(50_000)


class TestScaleRangeIsIndependentOfLength:
    """The defect this guards against made every multiscale feature a proxy for
    book length: a short text was described over seven window widths and a long
    one over eleven, so the same feature name answered a different question for
    each, and correlated with length at up to 0.57.
    """

    @pytest.mark.parametrize("n", [10_000, 50_000, 200_000, 700_000])
    def test_the_fluctuation_profile_uses_the_same_widths(self, n: int) -> None:
        widths, _ = fluctuation_profile(white(n=n))
        assert [int(w) for w in widths] == [16, 32, 64, 128, 256, 512, 1024]

    @pytest.mark.parametrize("n", [30_000, 120_000, 600_000])
    def test_wavelet_variance_describes_the_same_scales(self, n: int) -> None:
        widths, shares = wavelet_variance(white(n=n))
        assert [int(w) for w in widths] == [2**i for i in range(1, 11)]
        assert shares.sum() == pytest.approx(1.0)

    @pytest.mark.parametrize("n", [30_000, 120_000, 600_000])
    def test_the_wavelet_grid_has_the_same_shape(self, n: int) -> None:
        assert scale_position_energy(white(n=n)).shape == (16, 100)

    def test_a_text_too_short_for_the_full_range_is_refused(self) -> None:
        # Silently narrowing the range is what created the length dependence.
        widths, _ = fluctuation_profile(white(n=4_000))
        assert widths.size == 0
        assert np.isnan(dfa_exponent(white(n=4_000)))

    def test_features_no_longer_track_length_on_identical_processes(self) -> None:
        # Same generating process at four lengths: a length-free feature must
        # give the same answer, up to sampling noise.
        values = [
            multiscale_features(white(seed=s, n=n))["dfa_alpha"]
            for s, n in enumerate([20_000, 80_000, 320_000, 700_000])
        ]
        assert max(values) - min(values) < 0.05, values

    def test_the_wavelet_grid_localises_by_token_position_not_by_point(self) -> None:
        # A burst halfway through must land halfway through the grid whatever
        # the book's length, which requires a fixed tokens-per-point resolution.
        for n in (40_000, 400_000):
            series = white(n=n) * 0.1
            series[n // 2 : n // 2 + n // 40] += 8.0
            energy = scale_position_energy(series).mean(axis=0)
            assert 45 <= int(np.argmax(energy)) <= 57, n
