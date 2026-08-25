"""Level, variability, local dynamics and temporal dependence of a surprisal series.

All of these run on the raw token series. Smoothing or binning first would change
what they measure: successive-difference variance and lag-1 autocorrelation on a
binned contour describe the binning as much as the text.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy import signal

Series = npt.NDArray[np.float64]

DEFAULT_LAGS: tuple[int, ...] = (1, 2, 5, 10, 50, 100)


def level_features(series: Series) -> dict[str, float]:
    q25, q50, q75 = np.percentile(series, [25, 50, 75])
    sorted_values = np.sort(series)
    trim = int(0.05 * series.shape[0])
    trimmed = sorted_values[trim : series.shape[0] - trim] if trim else sorted_values
    return {
        "mean": float(np.mean(series)),
        "median": float(q50),
        "q25": float(q25),
        "q75": float(q75),
        "q95": float(np.percentile(series, 95)),
        "trimmed_mean": float(np.mean(trimmed)),
    }


def variability_features(series: Series) -> dict[str, float]:
    mean = float(np.mean(series))
    std = float(np.std(series, ddof=1))
    q25, q75 = np.percentile(series, [25, 75])
    return {
        "std": std,
        "variance": float(np.var(series, ddof=1)),
        # Surprisal is non-negative, so the mean cannot be negative; it can still
        # be zero for a fully predictable passage, which leaves CV undefined.
        "coefficient_of_variation": std / mean if mean > 0 else float("nan"),
        "iqr": float(q75 - q25),
        "mean_absolute_deviation": float(np.mean(np.abs(series - mean))),
        "burstiness": burstiness(series),
    }


def burstiness(series: Series) -> float:
    """Goh & Barabási burstiness: ``(sd - mean) / (sd + mean)``.

    Runs from -1 for a perfectly even series, through 0 for Poisson-like
    variation, towards 1 for a series dominated by rare large excursions.

    Despite the name, this is **order-invariant**: over a series of values it is
    a ratio of two marginal statistics and is unchanged by shuffling. The original
    measure is applied to inter-event *times*, where it does read temporal
    clustering. Hence its place in the variability group.
    """
    mean = float(np.mean(series))
    std = float(np.std(series, ddof=0))
    total = std + mean
    return (std - mean) / total if total > 0 else float("nan")


def local_dynamics_features(series: Series) -> dict[str, float]:
    """How sharply the series moves from token to token, and how often it spikes."""
    diffs = np.diff(series)
    std = float(np.std(series, ddof=1))
    # Prominence in units of the series' own spread, so peak counts stay
    # comparable across books with different overall surprisal levels.
    peaks, properties = signal.find_peaks(series, prominence=std)
    valleys, _ = signal.find_peaks(-series, prominence=std)
    n = series.shape[0]

    return {
        "successive_diff_variance": float(np.var(diffs, ddof=1))
        if diffs.size > 1
        else float("nan"),
        "mean_abs_successive_diff": float(np.mean(np.abs(diffs))) if diffs.size else float("nan"),
        "peak_density": float(peaks.shape[0] / n),
        "valley_density": float(valleys.shape[0] / n),
        "mean_peak_prominence": (
            float(np.mean(properties["prominences"])) if peaks.size else float("nan")
        ),
    }


def autocorrelation(series: Series, lags: tuple[int, ...] = DEFAULT_LAGS) -> dict[int, float]:
    """Sample autocorrelation of the mean-removed series at the given lags."""
    n = series.shape[0]
    centred = series - np.mean(series)
    denominator = float(np.dot(centred, centred))
    if denominator == 0:
        return dict.fromkeys(lags, float("nan"))
    return {
        lag: (
            float(np.dot(centred[:-lag], centred[lag:]) / denominator)
            if 0 < lag < n
            else float("nan")
        )
        for lag in lags
    }


def dependence_features(series: Series, lags: tuple[int, ...] = DEFAULT_LAGS) -> dict[str, float]:
    acf = autocorrelation(series, lags)
    features = {f"acf_lag{lag}": value for lag, value in acf.items()}
    features["acf_decay_lag"] = _decay_lag(series, max_lag=max(lags))
    return features


def _decay_lag(series: Series, max_lag: int) -> float:
    """First lag at which autocorrelation falls below 1/e.

    A single number for how far correlation reaches, without assuming the decay
    is exponential. NaN when it never drops within ``max_lag``.
    """
    threshold = 1.0 / np.e
    acf = autocorrelation(series, tuple(range(1, max_lag + 1)))
    for lag in range(1, max_lag + 1):
        value = acf[lag]
        if np.isnan(value):
            return float("nan")
        if value < threshold:
            return float(lag)
    return float("nan")
