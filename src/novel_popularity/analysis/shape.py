"""Shape of a measure's series within a book: swing, reversals and their size
(docs/research-plan.md)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class ShapeParams:
    n_bins: int
    """``B``"""
    smoothing_width: int
    """``w``, odd, in bins"""
    reversal_threshold: float
    """``delta``"""
    n_permutations: int
    """``P``"""

    def __post_init__(self) -> None:
        if self.smoothing_width < 1 or self.smoothing_width % 2 == 0:
            raise ValueError(
                f"smoothing_width must be odd and positive, got {self.smoothing_width}"
            )
        if self.n_bins - self.smoothing_width + 1 < 3:
            raise ValueError("need at least three smoothed bins to find a turning point")
        if self.n_permutations < 1:
            raise ValueError("n_permutations must be at least 1")


@dataclass(frozen=True)
class Shape:
    swing: float
    """``V``"""
    reversals: float
    """``R``"""
    reversal_size: float
    """``M``"""


def standardise(values: FloatArray) -> FloatArray:
    sd = values.std()
    if not np.isfinite(sd) or sd == 0:
        raise ValueError("cannot standardise a series with no spread")
    result: FloatArray = (values - values.mean()) / sd
    return result


def bin_of(positions: FloatArray, n_bins: int) -> npt.NDArray[np.int64]:
    return np.clip((positions * n_bins).astype(np.int64), 0, n_bins - 1)


def bin_means(values: FloatArray, bins: npt.NDArray[np.int64], n_bins: int) -> FloatArray:
    """Mean per bin; an empty bin is interpolated linearly, or copies the nearest at an end."""
    counts = np.bincount(bins, minlength=n_bins)
    sums = np.bincount(bins, weights=values, minlength=n_bins)
    filled = counts > 0
    index = np.arange(n_bins)
    means = np.empty(n_bins)
    means[filled] = sums[filled] / counts[filled]
    means[~filled] = np.interp(index[~filled], index[filled], means[filled])
    return means


def raw_shape(means: FloatArray, params: ShapeParams) -> Shape:
    """``V``, ``R`` and ``M`` of bin means, before the permutation correction."""
    width = params.smoothing_width
    smoothed = np.convolve(means, np.ones(width) / width, mode="valid")
    steps = np.diff(smoothed)
    turning = np.flatnonzero(steps[:-1] * steps[1:] < 0) + 1
    sizes = np.abs(np.diff(smoothed[turning]))
    counted = sizes[sizes >= params.reversal_threshold]
    return Shape(
        swing=float(np.mean(means**2)),
        reversals=float(len(counted)),
        reversal_size=float(counted.mean()) if len(counted) else 0.0,
    )


def shape_features(
    values: FloatArray, positions: FloatArray, params: ShapeParams, rng: np.random.Generator
) -> Shape:
    """Shape of the series less its mean over ``P`` shuffles of the values across positions."""
    standard = standardise(values)
    bins = bin_of(positions, params.n_bins)
    observed = raw_shape(bin_means(standard, bins, params.n_bins), params)
    shuffled = [
        raw_shape(bin_means(rng.permutation(standard), bins, params.n_bins), params)
        for _ in range(params.n_permutations)
    ]
    return Shape(
        swing=observed.swing - float(np.mean([s.swing for s in shuffled])),
        reversals=observed.reversals - float(np.mean([s.reversals for s in shuffled])),
        reversal_size=observed.reversal_size - float(np.mean([s.reversal_size for s in shuffled])),
    )


def spearman_brown(half_correlation: float) -> float:
    """Reliability of the whole from the correlation between two halves."""
    return 2 * half_correlation / (1 + half_correlation)
