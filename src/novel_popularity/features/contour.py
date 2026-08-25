"""Position-normalised surprisal contours.

Books differ in length, so comparing them at matching *positions* requires
mapping each book onto a common grid. Binning is a low-pass filter: features
computed on a 100-bin contour describe structure at the scale of hundredths of a
book and say nothing about token-to-token dynamics. Level, variability and
spectral features therefore run on the raw token series, not on this one.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from scipy import stats

Series = npt.NDArray[np.float64]

DEFAULT_N_BINS = 100


def resample_to_bins(series: Series, n_bins: int = DEFAULT_N_BINS) -> Series:
    """Average ``series`` within ``n_bins`` equal-width bins of relative position.

    Bins are equal in *position*, not in token count: with a sequence length that
    is not a multiple of ``n_bins`` some bins hold one more token than others.
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be positive, got {n_bins}")
    n = series.shape[0]
    if n < n_bins:
        raise ValueError(f"cannot resample {n} values into {n_bins} bins: some bins would be empty")

    bin_index = (np.arange(n) * n_bins) // n
    totals = np.bincount(bin_index, weights=series, minlength=n_bins)
    counts = np.bincount(bin_index, minlength=n_bins)
    return (totals / counts).astype(np.float64)


def _slope(values: Series) -> float:
    """Least-squares slope per unit of relative position across ``values``."""
    if values.shape[0] < 2:
        return float("nan")
    positions = np.linspace(0.0, 1.0, values.shape[0])
    return float(np.polyfit(positions, values, 1)[0])


def contour_features(contour: Series) -> dict[str, float]:
    """Shape descriptors for a position-normalised contour.

    Deliberately more than a single rising/falling arc: prior work finds a global
    arc explains little, so the split slopes, curvature and extremum locations are
    what carry the shape information here.
    """
    n = contour.shape[0]
    if n < 3:
        raise ValueError(f"contour needs at least 3 bins, got {n}")

    positions = np.linspace(0.0, 1.0, n)
    thirds = np.array_split(contour, 3)
    quadratic = np.polyfit(positions, contour, 2)

    # No contour_mean: averaging bin means recovers the series mean, so it would
    # duplicate `mean` exactly while adding another test to the FDR correction.
    return {
        "contour_std": float(np.std(contour, ddof=1)),
        "contour_slope": _slope(contour),
        "contour_slope_early": _slope(thirds[0]),
        "contour_slope_middle": _slope(thirds[1]),
        "contour_slope_late": _slope(thirds[2]),
        # Positive curvature is a U shape, negative an inverted U.
        "contour_curvature": float(quadratic[0]),
        "contour_auc": float(np.trapezoid(contour, positions)),
        "contour_argmax": float(np.argmax(contour) / (n - 1)),
        "contour_argmin": float(np.argmin(contour) / (n - 1)),
        "contour_range": float(np.max(contour) - np.min(contour)),
    }


def bin_stability(
    series: Sequence[Series], bin_counts: Sequence[int] = (90, 100, 110)
) -> dict[str, dict[int, float]]:
    """Rank correlation of every contour feature against the default bin count.

    A feature whose between-book ordering changes with the bin count is
    describing the grid rather than the book: ``argmin`` shifts by half a rank
    correlation between 100 bins and 110, while ``slope`` holds at 1.000 in the
    same books, so this is reported per feature rather than as one number.

    A function rather than a one-off, because it decided that a feature surviving
    correction could not be reported.
    """
    if DEFAULT_N_BINS not in bin_counts:
        raise ValueError(f"bin_counts must include the default {DEFAULT_N_BINS}: got {bin_counts}")
    if len(series) < 3:
        raise ValueError(f"need at least 3 books to correlate rankings, got {len(series)}")

    computed = {
        count: [contour_features(resample_to_bins(one, count)) for one in series]
        for count in bin_counts
    }
    reference = computed[DEFAULT_N_BINS]
    stability: dict[str, dict[int, float]] = {}
    for name in reference[0]:
        stability[name] = {
            count: float(
                stats.spearmanr(
                    [row[name] for row in reference], [row[name] for row in computed[count]]
                )[0]
            )
            for count in bin_counts
            if count != DEFAULT_N_BINS
        }
    return stability


def contour_excess(
    series: Series,
    *,
    n_bins: int = DEFAULT_N_BINS,
    n_shuffles: int = 5,
    seed: int = 0,
) -> dict[str, float]:
    """Contour features minus the value this book's own shuffling produces.

    The same quantity ``extract_features`` reports as ``contour_*_excess``, on
    its own so that a sensitivity analysis can vary the input series without
    paying for the multiscale features too.

    Defaults match ``features.SHUFFLE_SEED`` and ``features.N_SHUFFLES``; anything
    else produces numbers that must not be pooled with the stored feature table.
    """
    observed = contour_features(resample_to_bins(series, n_bins))
    rng = np.random.default_rng(seed)
    draws = [
        contour_features(resample_to_bins(rng.permutation(series), n_bins))
        for _ in range(n_shuffles)
    ]
    return {
        f"{name}_excess": value - float(np.mean([draw[name] for draw in draws]))
        for name, value in observed.items()
    }
