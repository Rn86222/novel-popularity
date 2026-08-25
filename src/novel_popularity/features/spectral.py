"""Frequency-domain description of a surprisal series.

This is where the multi-scale hypothesis is tested: a book whose information
content fluctuates on several timescales at once has power spread across the
spectrum, which shows up as high spectral entropy and a shallow slope, whereas a
book dominated by one rhythm concentrates power near a single frequency.

Frequencies are in cycles per token.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy import signal

Series = npt.NDArray[np.float64]

DEFAULT_SEGMENT_LENGTH = 4096
LOW_FREQUENCY_CUTOFF = 0.01
"""Boundary between "low" and "high" frequency, in cycles per token: structure
spanning more than ~100 tokens versus structure within a sentence or two."""


def power_spectrum(
    series: Series, segment_length: int = DEFAULT_SEGMENT_LENGTH
) -> tuple[Series, Series]:
    """Welch estimate of the mean-removed series, excluding the DC component.

    Welch rather than a raw periodogram because a single novel-length
    periodogram is far too noisy to compare across books.
    """
    nperseg = min(segment_length, series.shape[0])
    frequencies, power = signal.welch(series - np.mean(series), nperseg=nperseg)
    return frequencies[1:].astype(np.float64), power[1:].astype(np.float64)


def spectral_entropy(power: Series) -> float:
    """Shannon entropy of the normalised spectrum, scaled to [0, 1].

    1.0 means power is spread evenly across all frequencies (white noise);
    values near 0 mean a single frequency dominates.
    """
    total = float(np.sum(power))
    if total <= 0 or power.shape[0] < 2:
        return float("nan")
    distribution = power / total
    nonzero = distribution[distribution > 0]
    entropy = float(-np.sum(nonzero * np.log(nonzero)))
    return entropy / float(np.log(power.shape[0]))


def spectral_slope(frequencies: Series, power: Series) -> float:
    """Slope of log power against log frequency.

    Near 0 for white noise, near -1 for pink noise, near -2 for a random walk.
    """
    valid = (frequencies > 0) & (power > 0)
    if int(np.count_nonzero(valid)) < 2:
        return float("nan")
    return float(np.polyfit(np.log(frequencies[valid]), np.log(power[valid]), 1)[0])


def spectral_features(
    series: Series,
    *,
    segment_length: int = DEFAULT_SEGMENT_LENGTH,
    low_frequency_cutoff: float = LOW_FREQUENCY_CUTOFF,
) -> dict[str, float]:
    frequencies, power = power_spectrum(series, segment_length)
    if frequencies.size == 0:
        raise ValueError("series is too short to estimate a spectrum")

    is_low = frequencies < low_frequency_cutoff
    low_power = float(np.sum(power[is_low]))
    high_power = float(np.sum(power[~is_low]))

    return {
        "spectral_entropy": spectral_entropy(power),
        "spectral_slope": spectral_slope(frequencies, power),
        "dominant_frequency": float(frequencies[int(np.argmax(power))]),
        "low_frequency_power": low_power,
        "high_frequency_power": high_power,
        "low_high_power_ratio": low_power / high_power if high_power > 0 else float("nan"),
        "spectral_centroid": float(np.sum(frequencies * power) / np.sum(power)),
    }
