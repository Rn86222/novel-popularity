"""Feature tests use inputs whose answers are known analytically.

A feature that merely "runs" is worthless: these check that each statistic moves
the way the underlying construct requires.
"""

import numpy as np
import numpy.typing as npt
import pytest

from novel_popularity.features import (
    LEADING_TRIM,
    N_SHUFFLES,
    ORDER_INVARIANT,
    SHUFFLE_SEED,
    FeatureSettings,
    extract_features,
    feature_names,
    features_from_document,
    order_dependent_names,
    resample_to_bins,
)
from novel_popularity.features.contour import bin_stability, contour_excess, contour_features
from novel_popularity.features.spectral import (
    power_spectrum,
    spectral_entropy,
    spectral_features,
    spectral_slope,
)
from novel_popularity.features.temporal import autocorrelation, burstiness
from novel_popularity.surprisal import ScoredDocument, ScoringMetadata

SCORING_METADATA = ScoringMetadata(
    model_id="Qwen/Qwen3-1.7B-Base",
    revision="a" * 40,
    tokenizer_id="Qwen/Qwen3-1.7B-Base",
    dtype="bfloat16",
    device="cuda",
    max_position_embeddings=32768,
    window_size=4096,
    context_prefix=2048,
    transformers_version="5.15.0",
    torch_version="2.13.0+cu126",
)

Series = npt.NDArray[np.float64]


def sine(n: int, cycles_per_token: float, amplitude: float = 1.0) -> Series:
    t = np.arange(n, dtype=np.float64)
    return amplitude * np.sin(2 * np.pi * cycles_per_token * t)


def ar1(n: int, phi: float, seed: int = 0) -> Series:
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(n)
    series = np.empty(n, dtype=np.float64)
    series[0] = noise[0]
    for i in range(1, n):
        series[i] = phi * series[i - 1] + noise[i]
    return series


class TestBurstiness:
    def test_constant_series_is_maximally_even(self) -> None:
        assert burstiness(np.full(1000, 3.0)) == pytest.approx(-1.0)

    def test_rare_large_excursions_push_it_up(self) -> None:
        even = np.full(1000, 1.0)
        spiky = np.full(1000, 0.1)
        spiky[::100] = 50.0
        assert burstiness(spiky) > burstiness(even)

    def test_it_is_scale_invariant(self) -> None:
        rng = np.random.default_rng(0)
        series = np.abs(rng.standard_normal(1000)) + 0.5
        assert burstiness(series * 7.0) == pytest.approx(burstiness(series))


class TestAutocorrelation:
    def test_lag1_recovers_the_ar1_coefficient(self) -> None:
        acf = autocorrelation(ar1(200_000, phi=0.7), lags=(1,))
        assert acf[1] == pytest.approx(0.7, abs=0.02)

    def test_white_noise_is_uncorrelated(self) -> None:
        rng = np.random.default_rng(1)
        acf = autocorrelation(rng.standard_normal(100_000), lags=(1, 10))
        assert acf[1] == pytest.approx(0.0, abs=0.02)
        assert acf[10] == pytest.approx(0.0, abs=0.02)

    def test_a_periodic_series_correlates_at_its_period(self) -> None:
        period = 20
        acf = autocorrelation(sine(10_000, 1 / period), lags=(period, period // 2))
        assert acf[period] == pytest.approx(1.0, abs=0.01)
        assert acf[period // 2] == pytest.approx(-1.0, abs=0.01)

    def test_constant_series_has_undefined_correlation(self) -> None:
        assert np.isnan(autocorrelation(np.full(100, 2.0), lags=(1,))[1])


class TestSpectral:
    def test_dominant_frequency_matches_an_injected_oscillation(self) -> None:
        frequency = 0.02
        features = spectral_features(sine(20_000, frequency))
        assert features["dominant_frequency"] == pytest.approx(frequency, abs=0.002)

    def test_white_noise_has_a_flat_spectrum(self) -> None:
        rng = np.random.default_rng(2)
        frequencies, power = power_spectrum(rng.standard_normal(100_000))
        assert spectral_slope(frequencies, power) == pytest.approx(0.0, abs=0.1)
        assert spectral_entropy(power) > 0.95

    def test_a_random_walk_is_dominated_by_low_frequencies(self) -> None:
        rng = np.random.default_rng(3)
        walk = np.cumsum(rng.standard_normal(100_000))
        frequencies, power = power_spectrum(walk)
        assert spectral_slope(frequencies, power) < -1.5
        features = spectral_features(walk)
        assert features["low_high_power_ratio"] > 1.0

    def test_entropy_is_lowest_for_a_single_tone(self) -> None:
        rng = np.random.default_rng(4)
        _, tone_power = power_spectrum(sine(20_000, 0.05))
        _, noise_power = power_spectrum(rng.standard_normal(20_000))
        assert spectral_entropy(tone_power) < spectral_entropy(noise_power)


class TestContour:
    def test_binning_a_ramp_gives_a_ramp(self) -> None:
        contour = resample_to_bins(np.linspace(0.0, 1.0, 10_000), n_bins=100)
        assert contour[0] < contour[50] < contour[-1]
        assert np.all(np.diff(contour) > 0)
        np.testing.assert_allclose(np.diff(contour), np.diff(contour)[0], rtol=1e-3)

    def test_binning_preserves_the_overall_mean(self) -> None:
        rng = np.random.default_rng(5)
        series = rng.standard_normal(10_000)
        assert np.mean(resample_to_bins(series, 100)) == pytest.approx(np.mean(series), abs=1e-10)

    def test_bins_are_evenly_sized_when_length_does_not_divide(self) -> None:
        contour = resample_to_bins(np.ones(1007), n_bins=100)
        np.testing.assert_allclose(contour, 1.0)

    def test_too_few_values_to_fill_the_bins_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            resample_to_bins(np.ones(50), n_bins=100)

    def test_slope_and_curvature_read_the_intended_shape(self) -> None:
        positions = np.linspace(0.0, 1.0, 100)
        rising = contour_features(positions)
        assert rising["contour_slope"] == pytest.approx(1.0, abs=0.01)
        assert rising["contour_curvature"] == pytest.approx(0.0, abs=0.01)
        assert rising["contour_argmax"] == pytest.approx(1.0)

        u_shaped = contour_features((positions - 0.5) ** 2)
        assert u_shaped["contour_curvature"] > 0
        assert u_shaped["contour_argmin"] == pytest.approx(0.5, abs=0.02)

        arch = contour_features(-((positions - 0.5) ** 2))
        assert arch["contour_curvature"] < 0
        assert arch["contour_argmax"] == pytest.approx(0.5, abs=0.02)


class TestOrderInvariance:
    """The distinction the whole temporal hypothesis rests on.

    Misfiling a marginal statistic as a temporal one made an order-invariant
    quantity look like evidence about narrative structure, so the classification
    is asserted here rather than maintained by hand.
    """

    @staticmethod
    def real_and_shuffled() -> tuple[dict[str, float], dict[str, float]]:
        rng = np.random.default_rng(11)
        series = np.abs(np.cumsum(rng.standard_normal(40_000)) / 20 + rng.standard_normal(40_000))
        shuffled = np.random.default_rng(12).permutation(series)
        return (
            extract_features(series, shuffle_baseline=False),
            extract_features(shuffled, shuffle_baseline=False),
        )

    def test_declared_invariant_features_really_do_not_move(self) -> None:
        real, shuffled = self.real_and_shuffled()
        for name in ORDER_INVARIANT:
            assert real[name] == pytest.approx(shuffled[name], rel=1e-9), name

    def test_declared_order_dependent_features_actually_move(self) -> None:
        real, shuffled = self.real_and_shuffled()
        unmoved = [
            name
            for name in order_dependent_names()
            if real[name] == pytest.approx(shuffled[name], rel=1e-9)
        ]
        assert not unmoved, f"declared order-dependent but shuffle-invariant: {unmoved}"

    def test_the_two_groups_together_cover_every_feature(self) -> None:
        covered = set(ORDER_INVARIANT) | set(order_dependent_names())
        uncovered = {n for n in feature_names() if not n.endswith("_excess")} - covered
        assert not uncovered


class TestShuffleBaseline:
    def test_excess_columns_exist_only_for_order_dependent_features(self) -> None:
        rng = np.random.default_rng(13)
        features = extract_features(np.abs(rng.standard_normal(40_000)))
        for name in order_dependent_names():
            assert f"{name}_excess" in features
        for name in ORDER_INVARIANT:
            assert f"{name}_excess" not in features

    def test_white_noise_shows_almost_no_excess_structure(self) -> None:
        rng = np.random.default_rng(14)
        features = extract_features(np.abs(rng.standard_normal(60_000)))
        # A shuffled white series is still white, so real minus baseline ~ 0.
        assert abs(features["dfa_alpha_excess"]) < 0.1
        assert abs(features["contour_range_excess"]) < 0.1

    def test_a_structured_series_shows_clear_excess_structure(self) -> None:
        rng = np.random.default_rng(15)
        t = np.arange(60_000, dtype=np.float64)
        structured = np.abs(np.sin(2 * np.pi * t / 8192) + 0.3 * rng.standard_normal(60_000))
        features = extract_features(structured)
        assert features["dfa_alpha_excess"] > 0.2
        assert features["contour_range_excess"] > 0.2


class TestExtractFeatures:
    def test_it_returns_every_group(self) -> None:
        rng = np.random.default_rng(6)
        features = extract_features(np.abs(rng.standard_normal(20_000)))
        for expected in [
            "mean",
            "burstiness",
            "peak_density",
            "acf_lag1",
            "spectral_entropy",
            "contour_slope",
        ]:
            assert expected in features
        assert all(isinstance(v, float) for v in features.values())

    def test_undefined_values_are_rejected_rather_than_silently_dropped(self) -> None:
        series = np.abs(np.random.default_rng(7).standard_normal(1000))
        series[10] = np.nan
        with pytest.raises(ValueError, match="undefined"):
            extract_features(series)

    def test_series_too_short_to_estimate_are_rejected(self) -> None:
        with pytest.raises(ValueError, match="below the"):
            extract_features(np.ones(100))


class TestBinStability:
    """The bin count is an arbitrary parameter. A feature whose between-book
    ordering follows it is describing the grid rather than the book, and one of
    the features that survived correction in the second pilot turned out to be
    exactly that.
    """

    @staticmethod
    def ramps(n: int = 40, seed: int = 0) -> list[npt.NDArray[np.float64]]:
        """Books that differ in trend, with noise on top of it."""
        rng = np.random.default_rng(seed)
        return [
            np.linspace(0.0, slope, 20_000) + rng.normal(scale=0.5, size=20_000)
            for slope in np.linspace(-2.0, 2.0, n)
        ]

    def test_a_trend_ranks_the_same_however_the_book_is_binned(self) -> None:
        stability = bin_stability(self.ramps())
        assert min(stability["contour_slope"].values()) > 0.99

    @staticmethod
    def trendless(n: int = 40, seed: int = 0) -> list[npt.NDArray[np.float64]]:
        """Books with no dominant trend — which is what real contours look like."""
        rng = np.random.default_rng(seed)
        return [rng.normal(scale=1.0, size=20_000) for _ in range(n)]

    def test_the_position_of_the_minimum_does_not(self) -> None:
        # Without a trend to pin it, the lowest bin is close to arbitrary, so the
        # ordering it induces across books barely survives a change of grid. A
        # strong ramp would hide this by holding the minimum at one end.
        stability = bin_stability(self.trendless())
        assert max(stability["contour_argmin"].values()) < 0.5

    def test_the_trend_is_stable_even_without_one_to_find(self) -> None:
        # The contrast is the point: on the same trendless books, slope keeps its
        # ordering. Instability is a property of the feature, not of the input.
        stability = bin_stability(self.trendless())
        assert min(stability["contour_slope"].values()) > 0.99

    def test_the_default_bin_count_must_be_among_those_compared(self) -> None:
        with pytest.raises(ValueError, match="must include the default"):
            bin_stability(self.ramps(), bin_counts=(90, 110))

    def test_too_few_books_to_rank_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="at least 3 books"):
            bin_stability(self.ramps(n=2))


class TestContourExcess:
    """The order-dependent part of the contour features, on its own."""

    def test_a_rising_series_has_positive_slope_excess(self) -> None:
        rising = np.linspace(0.0, 1.0, 10_000)
        excess = contour_excess(rising)
        assert excess["contour_slope_excess"] > 0.9
        assert excess["contour_slope_early_excess"] > 0

    def test_shuffling_the_input_leaves_no_excess(self) -> None:
        """Excess is measured against shuffling, so a shuffled book must score zero."""
        rng = np.random.default_rng(2)
        shuffled = rng.permutation(np.linspace(0.0, 1.0, 10_000))
        excess = contour_excess(shuffled)
        assert abs(excess["contour_slope_excess"]) < 0.1

    def test_it_matches_what_extract_features_reports(self) -> None:
        """Same numbers as the stored table, or the sensitivity analysis is of
        a different quantity than the one whose robustness is in question."""
        rng = np.random.default_rng(3)
        series = np.cumsum(rng.standard_normal(20_000)) / 50 + 5.0
        full = extract_features(series)
        alone = contour_excess(series, n_shuffles=N_SHUFFLES, seed=SHUFFLE_SEED)
        for name, value in alone.items():
            assert value == pytest.approx(full[name], rel=1e-9), name


def test_the_shuffle_seed_changes_the_excess_but_not_the_measured_value() -> None:
    rng = np.random.default_rng(0)
    series = np.abs(rng.standard_normal(4096)) + 1.0

    first = extract_features(series, shuffle_seed=0)
    second = extract_features(series, shuffle_seed=1)

    assert first["contour_slope"] == second["contour_slope"]
    assert first["contour_slope_excess"] != second["contour_slope_excess"]


class TestLeadingTrim:
    """Front matter is in the scored text and neither preprocessing removes it,
    so it is dropped here instead — by a token count, because as a share of a
    book the window it contaminates runs from 0.53% to 40%."""

    def make_document(self, n_tokens: int) -> ScoredDocument:
        rng = np.random.default_rng(0)
        surprisal = np.abs(rng.standard_normal(n_tokens)).astype(np.float32)
        surprisal[0] = np.nan
        return ScoredDocument(
            token_ids=np.arange(n_tokens, dtype=np.int32),
            surprisal=surprisal,
            metadata=SCORING_METADATA,
        )

    def test_the_head_of_the_series_is_not_measured(self) -> None:
        document = self.make_document(LEADING_TRIM + 4_000)
        trimmed = features_from_document(document, shuffle_baseline=False)
        whole = features_from_document(
            document, settings=FeatureSettings(leading_trim=0), shuffle_baseline=False
        )
        assert trimmed["mean"] != whole["mean"]

    def test_it_matches_measuring_the_tail_directly(self) -> None:
        document = self.make_document(LEADING_TRIM + 4_000)
        # nan_ok: a few features are undefined for white noise, and NaN is not
        # equal to itself.
        assert features_from_document(document, shuffle_baseline=False) == pytest.approx(
            extract_features(
                document.scored[LEADING_TRIM:].astype(np.float64), shuffle_baseline=False
            ),
            nan_ok=True,
        )

    def test_a_book_with_too_little_left_is_refused(self) -> None:
        # Counted out loudly rather than measured on what remains: the caller
        # drops the book, which is the honest outcome for 7 books of 3,554.
        document = self.make_document(LEADING_TRIM + 100)
        with pytest.raises(ValueError, match="below the"):
            features_from_document(document)
