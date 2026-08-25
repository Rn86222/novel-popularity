"""Turn a token-level surprisal sequence into a fixed-length feature vector.

Which series a feature is computed on is part of its definition: binning is a
low-pass filter, so the same formula over the raw series and over a contour
measures different things.

- level, variability, local dynamics, temporal dependence, spectral: raw tokens
- multiscale: raw tokens, resolved by scale
- contour: position-normalised bins

Features divide into two kinds and must not be confused. :data:`ORDER_INVARIANT`
ones are unchanged by shuffling the series: they describe the distribution of
surprisal values and say nothing about when those values occur, so the temporal
hypothesis can only live in the rest. ``burstiness`` sounds temporal and is not.

Since any long series reads non-zero on every order-dependent feature,
:func:`extract_features` also scores a shuffled copy and reports ``*_excess``:
what is left once this book's own distribution of values is accounted for.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np
import numpy.typing as npt

from novel_popularity.surprisal import ScoredDocument

from .contour import DEFAULT_N_BINS, contour_features, resample_to_bins
from .multiscale import (
    DEFAULT_SCALES,
    TOKENS_PER_POINT,
    WAVELET_LEVELS,
    dfa_exponent,
    min_tokens,
    multiscale_features,
    wavelet_variance,
)
from .spectral import spectral_features
from .temporal import (
    DEFAULT_LAGS,
    burstiness,
    dependence_features,
    level_features,
    local_dynamics_features,
    variability_features,
)

__all__ = [
    "DEFAULT_LAGS",
    "DEFAULT_N_BINS",
    "LEADING_TRIM",
    "ORDER_INVARIANT",
    "burstiness",
    "contour_features",
    "dfa_exponent",
    "extract_features",
    "feature_names",
    "features_from_document",
    "multiscale_features",
    "order_dependent_names",
    "resample_to_bins",
    "spectral_features",
    "wavelet_variance",
]

MIN_TOKENS = 512
"""Below this the spectral and dependence estimates are too noisy to compare."""

SHUFFLE_SEED = 0
"""Fixed so a book's baseline is reproducible. Held in one place rather than
defaulted per call site, since two different baselines are not comparable."""

N_SHUFFLES = 5
"""Permutations averaged into the baseline.

A single permutation is itself a random draw, so subtracting it would leave that
draw's noise in every ``*_excess`` value. Averaging cuts the baseline's own
standard error by sqrt(N) at a cost of well under a second per book."""

ORDER_INVARIANT: frozenset[str] = frozenset(
    {
        "n_tokens",
        # Level
        "mean",
        "median",
        "q25",
        "q75",
        "q95",
        "trimmed_mean",
        # Variability — including burstiness, which is a ratio of two marginal
        # statistics despite its name.
        "std",
        "variance",
        "coefficient_of_variation",
        "iqr",
        "mean_absolute_deviation",
        "burstiness",
    }
)
"""Features a shuffle cannot change. Asserted by the test suite rather than
trusted: this list being wrong is what made a marginal statistic look temporal."""


LEADING_TRIM = 6_144
"""Scored tokens dropped from the head of every book before anything is measured.

Enough for the front matter that neither preprocessing removes — and that is not
always even a prefix — plus one window, which front matter contaminates ahead of
itself. A count and not a share: the window is a fixed number of tokens, so as a
share of a book it correlates -0.90 with log length, a confound in this study."""


@dataclass(frozen=True)
class FeatureSettings:
    """The quantities defined in tokens, all calibrated on English.

    A corpus in another language measures a different amount of text at the same
    numbers, so they are passed rather than read from module level. Recorded with
    the table, since features computed under different settings must not pool.
    """

    scales: tuple[int, ...] = DEFAULT_SCALES
    leading_trim: int = LEADING_TRIM
    tokens_per_point: int = TOKENS_PER_POINT
    wavelet_levels: int = WAVELET_LEVELS
    n_bins: int = DEFAULT_N_BINS

    @property
    def min_tokens(self) -> int:
        """Analysable tokens a book needs, after the trim."""
        return min_tokens(self.scales)

    @property
    def required_tokens(self) -> int:
        """Scored tokens a book needs, trim and undefined first token included."""
        return self.leading_trim + self.min_tokens + 1

    def as_columns(self) -> dict[str, object]:
        """Provenance to carry on every row of the feature table."""
        return {
            "feature_scales": ",".join(str(scale) for scale in self.scales),
            "feature_leading_trim": self.leading_trim,
            "feature_tokens_per_point": self.tokens_per_point,
            "feature_wavelet_levels": self.wavelet_levels,
            "feature_n_bins": self.n_bins,
        }


def _base_features(series: npt.NDArray[np.float64], settings: FeatureSettings) -> dict[str, float]:
    features: dict[str, float] = {"n_tokens": float(series.shape[0])}
    features.update(level_features(series))
    features.update(variability_features(series))
    features.update(local_dynamics_features(series))
    features.update(dependence_features(series))
    features.update(spectral_features(series))
    features.update(
        multiscale_features(
            series,
            settings.scales,
            tokens_per_point=settings.tokens_per_point,
            wavelet_levels=settings.wavelet_levels,
        )
    )
    features.update(contour_features(resample_to_bins(series, settings.n_bins)))
    return features


def extract_features(
    surprisal: npt.NDArray[np.float64],
    *,
    settings: FeatureSettings | None = None,
    shuffle_baseline: bool = True,
    shuffle_seed: int = SHUFFLE_SEED,
) -> dict[str, float]:
    """Compute every feature group for one book's surprisal series.

    Args:
        surprisal: Token-level surprisal in nats, with no undefined values.
        settings: Window widths, trim and resolution; see :class:`FeatureSettings`.
        shuffle_baseline: Also score a shuffled copy and emit ``*_excess``
            columns for the order-dependent features. Turn this off only for
            speed; without it there is no way to separate measured structure
            from what the value distribution produces on its own.
        shuffle_seed: Seed for the shuffled copies. Exposed because the excess
            of a feature that carries no order information is the shuffle's own
            randomness, and the way to find those features is to recompute under
            a second seed and see which ones rank books differently.
    """
    series = np.asarray(surprisal, dtype=np.float64)
    if series.ndim != 1:
        raise ValueError(f"expected a 1-D series, got {series.ndim}-D")
    if np.isnan(series).any():
        raise ValueError("series contains undefined values; drop them before extracting features")
    settings = settings or FeatureSettings()
    if series.shape[0] < MIN_TOKENS:
        raise ValueError(f"series of {series.shape[0]} tokens is below the {MIN_TOKENS} minimum")

    features = _base_features(series, settings)
    if not shuffle_baseline:
        return features

    rng = np.random.default_rng(shuffle_seed)
    draws = [_base_features(rng.permutation(series), settings) for _ in range(N_SHUFFLES)]
    for name in list(features):
        if name not in ORDER_INVARIANT:
            baseline = float(np.mean([draw[name] for draw in draws]))
            features[f"{name}_excess"] = features[name] - baseline
    return features


def features_from_document(
    document: ScoredDocument,
    *,
    settings: FeatureSettings | None = None,
    shuffle_baseline: bool = True,
    shuffle_seed: int = SHUFFLE_SEED,
) -> dict[str, float]:
    """Feature vector for a scored document.

    Skips the undefined first token, and :attr:`FeatureSettings.leading_trim`
    after it.
    """
    settings = settings or FeatureSettings()
    return extract_features(
        document.scored[settings.leading_trim :].astype(np.float64),
        settings=settings,
        shuffle_baseline=shuffle_baseline,
        shuffle_seed=shuffle_seed,
    )


@cache
def feature_names() -> tuple[str, ...]:
    """Names ``extract_features`` produces, derived from the function itself.

    Analysis code needs to tell surprisal features apart from the metadata
    columns sitting beside them in a table. Deriving the list here rather than
    hard-coding it means adding a feature cannot silently leave it out of the
    analysis.
    """
    rng = np.random.default_rng(0)
    probe = np.abs(rng.standard_normal(min_tokens() * 64))
    return tuple(extract_features(probe))


@cache
def order_dependent_names() -> tuple[str, ...]:
    """Feature names that carry information about the order of the series."""
    return tuple(
        name
        for name in feature_names()
        if name not in ORDER_INVARIANT and not name.endswith("_excess")
    )
