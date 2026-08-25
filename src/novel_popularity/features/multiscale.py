"""Where in scale does a surprisal series carry structure?

Token-level surprisal is near-white while the position-normalised contour varies
several times more than a shuffled series does, so what structure there is sits
at coarse scales. A Welch spectrum averages position away and a fixed-width
contour fixes the scale, so neither can say where the transition is. These
functions resolve scale explicitly, and :func:`scale_position_energy` keeps
position alongside it, which is what the multi-scale hypothesis is about.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pywt

Series = npt.NDArray[np.float64]

DEFAULT_SCALES: tuple[int, ...] = (16, 32, 64, 128, 256, 512, 1024)
"""Window widths in tokens, dyadic from a sentence or two up to a long scene.

**Every book must be measured over the same scales.** An earlier version let the
range grow with the text, so the same feature name answered a different question
per book and the result became a proxy for length — which predicts popularity.

The ceiling costs books: ``max`` here times :data:`MIN_SEGMENTS` is the length a
book must have to be analysed at all (:data:`novel_popularity.pipeline.MIN_TOKENS`
derives from it). Raising it is a trade to make deliberately."""

TOKENS_PER_POINT = 32
"""Tokens averaged into one point before the continuous wavelet transform.

Fixed *resolution* rather than fixed length. Downsampling every book to the same
number of points would make one point mean 4 tokens in a short book and 92 in a
long one, so a wavelet scale of "8 points" would be a different span of text in
each — the same defect as the growing scale range, in a different disguise."""

WAVELET = "morl"
"""Morlet: a good frequency localisation, which is what matters when the
question is which scales carry variance rather than where an edge sits."""

WAVELET_LEVELS = 10
"""Dyadic levels kept, covering scales of 2 to 1024 tokens for every book."""

MIN_SEGMENTS = 8
"""A scale is only reported when the series affords this many independent
windows; fewer makes the fluctuation estimate noise."""


def min_tokens(scales: tuple[int, ...] = DEFAULT_SCALES) -> int:
    """Analysable tokens the coarsest of ``scales`` needs."""
    return max(scales) * MIN_SEGMENTS


def fluctuation_profile(
    series: Series, scales: tuple[int, ...] = DEFAULT_SCALES
) -> tuple[Series, Series]:
    """Detrended fluctuation size at each window width.

    Follows DFA: integrate the mean-removed series, then for each window width
    fit and subtract a linear trend inside every window and take the root mean
    square of what is left. Detrending is what separates genuine long-range
    correlation from a slow drift in the mean.

    Returns the usable scales and ``F(n)`` at each.
    """
    n = series.shape[0]
    profile = np.cumsum(series - np.mean(series))

    if n < max(scales) * MIN_SEGMENTS:
        # Refuse rather than silently measure over a narrower range than other
        # books, which is what made this feature a proxy for length.
        return np.empty(0), np.empty(0)

    usable, fluctuations = [], []
    for width in scales:
        n_segments = n // width
        if n_segments < MIN_SEGMENTS:
            continue
        segments = profile[: n_segments * width].reshape(n_segments, width)
        positions = np.arange(width, dtype=np.float64)
        # Least-squares line per segment, vectorised over segments.
        design = np.vstack([positions, np.ones(width)]).T
        coefficients, *_ = np.linalg.lstsq(design, segments.T, rcond=None)
        residuals = segments.T - design @ coefficients
        fluctuations.append(float(np.sqrt(np.mean(residuals**2))))
        usable.append(width)

    return np.asarray(usable, dtype=np.float64), np.asarray(fluctuations, dtype=np.float64)


def dfa_exponent(series: Series, scales: tuple[int, ...] = DEFAULT_SCALES) -> float:
    """Scaling exponent alpha from ``F(n) ~ n**alpha``.

    0.5 is uncorrelated noise, 1.0 is 1/f, 1.5 is a random walk. Below 0.5 means
    anti-correlation. A single number for how far correlation reaches, without
    assuming any particular decay shape.
    """
    widths, fluctuations = fluctuation_profile(series, scales)
    valid = (widths > 0) & (fluctuations > 0)
    if int(np.count_nonzero(valid)) < 3:
        return float("nan")
    return float(np.polyfit(np.log(widths[valid]), np.log(fluctuations[valid]), 1)[0])


def wavelet_variance(series: Series, max_level: int | None = None) -> tuple[Series, Series]:
    """Variance carried by each dyadic scale.

    Uses a maximal-overlap (undecimated) discrete transform, so every scale keeps
    the full series length and the decomposition is shift-invariant — a decimated
    transform would make the answer depend on where the book happens to start.

    Returns the centre width of each scale in tokens, and its share of variance.
    """
    # A fixed level count, so the scales described are the same for every book.
    levels = max_level or WAVELET_LEVELS
    if series.shape[0] < 2**levels * 2:
        return np.empty(0), np.empty(0)

    coefficients = pywt.swt(
        _pad_for_levels(series, levels), "db4", level=levels, trim_approx=True, norm=True
    )
    # swt returns [approximation, detail_at_coarsest, ..., detail_at_finest].
    details = coefficients[1:][::-1]
    variances = np.asarray([float(np.var(d)) for d in details], dtype=np.float64)
    widths = np.asarray([2.0 ** (i + 1) for i in range(len(details))], dtype=np.float64)

    total = float(np.sum(variances))
    shares = variances / total if total > 0 else variances
    return widths, shares


def _pad_for_levels(series: Series, levels: int) -> Series:
    """Reflect-pad to the next multiple of ``2**levels``.

    The undecimated transform needs a length divisible by ``2**levels``; padding
    to the next power of two instead would append up to a whole mirrored copy of
    the book, which is real signal added to a variance estimate.

    Reflection rather than zeros: zero padding introduces a large artificial step
    at the join, which the finest scales would read as genuine structure.
    """
    block = 1 << levels
    remainder = series.shape[0] % block
    if remainder == 0:
        return series
    return np.pad(series, (0, block - remainder), mode="reflect")


def scale_position_energy(
    series: Series,
    *,
    n_scales: int = 16,
    n_positions: int = 100,
    tokens_per_point: int = TOKENS_PER_POINT,
) -> Series:
    """Continuous wavelet energy on a scale-by-position grid.

    The series is first averaged at a fixed resolution of ``tokens_per_point``.
    That is partly for speed — the fine scales are known to be white, so keeping
    them would spend the transform resolving noise — but mainly so that a wavelet
    scale means the same span of text in every book.

    Returns an ``(n_scales, n_positions)`` array of mean squared coefficients,
    finest scale first.
    """
    reduced = _reduce_by(series, tokens_per_point)
    if reduced.shape[0] < 4 * n_scales:
        return np.empty((0, 0))

    # Scales in points, hence a fixed span in tokens: 2*32 = 64 up to 32*32 = 1024,
    # matching the range the fluctuation profile covers.
    widths = np.geomspace(2, 32, n_scales)
    coefficients, _ = pywt.cwt(reduced - np.mean(reduced), widths, WAVELET)
    energy = np.abs(coefficients) ** 2

    edges = (np.arange(reduced.shape[0]) * n_positions) // reduced.shape[0]
    grid = np.vstack(
        [
            np.bincount(edges, weights=row, minlength=n_positions)
            / np.bincount(edges, minlength=n_positions)
            for row in energy
        ]
    )
    return grid.astype(np.float64)


def _reduce_by(series: Series, tokens_per_point: int) -> Series:
    """Average consecutive runs of ``tokens_per_point`` into one point each."""
    n_points = series.shape[0] // tokens_per_point
    if n_points < 1:
        return series
    usable = series[: n_points * tokens_per_point]
    return usable.reshape(n_points, tokens_per_point).mean(axis=1).astype(np.float64)


def _log_slope(x: Series, y: Series) -> float:
    """Slope of log y against log x, undefined when either side has non-positives."""
    if x.size < 2 or np.any(x <= 0) or np.any(y <= 0):
        return float("nan")
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def _entropy(distribution: Series) -> float:
    """Shannon entropy scaled to [0, 1] over the length of ``distribution``."""
    total = float(np.sum(distribution))
    if total <= 0 or distribution.shape[0] < 2:
        return float("nan")
    normalised = distribution / total
    nonzero = normalised[normalised > 0]
    return float(-np.sum(nonzero * np.log(nonzero)) / np.log(distribution.shape[0]))


def mix_features(grid: Series) -> dict[str, float]:
    """How the scale mix behaves along the book, from a scale-by-position grid.

    ``cwt_mix_dispersion`` is how far the mix strays from its own average. It does
    *not* read the order: permuting the columns of the grid leaves it identical.

    The other two do. ``cwt_mix_drift`` is the mix over the book's second half
    against its first; ``cwt_mix_turnover`` is how much it churns between
    neighbouring positions. A one-way change is high on the first and low on the
    second, an alternating one the reverse.
    """
    shares = grid / np.maximum(grid.sum(axis=0, keepdims=True), 1e-12)
    half = shares.shape[1] // 2
    return {
        "cwt_mix_dispersion": float(np.mean(np.abs(shares - shares.mean(axis=1, keepdims=True)))),
        "cwt_mix_drift": float(
            np.sum(np.abs(shares[:, half:].mean(axis=1) - shares[:, :half].mean(axis=1)))
        ),
        "cwt_mix_turnover": float(np.mean(np.sum(np.abs(np.diff(shares, axis=1)), axis=0))),
    }


def multiscale_features(
    series: Series,
    scales: tuple[int, ...] = DEFAULT_SCALES,
    *,
    tokens_per_point: int = TOKENS_PER_POINT,
    wavelet_levels: int = WAVELET_LEVELS,
) -> dict[str, float]:
    """Scale-resolved description of one book's surprisal series."""
    features: dict[str, float] = {"dfa_alpha": dfa_exponent(series, scales)}

    widths, fluctuations = fluctuation_profile(series, scales)
    if widths.size >= 4 and np.all(fluctuations > 0):
        # Split the profile in two and fit each half: a single exponent hides a
        # crossover, and the pilot suggests fine and coarse scales differ.
        half = widths.size // 2
        features["dfa_alpha_fine"] = _log_slope(widths[:half], fluctuations[:half])
        features["dfa_alpha_coarse"] = _log_slope(widths[half:], fluctuations[half:])
        features["dfa_crossover"] = features["dfa_alpha_coarse"] - features["dfa_alpha_fine"]
    else:
        features |= dict.fromkeys(
            ("dfa_alpha_fine", "dfa_alpha_coarse", "dfa_crossover"), float("nan")
        )

    scale_widths, shares = wavelet_variance(series, wavelet_levels)
    if shares.size:
        features["wavelet_scale_entropy"] = _entropy(shares)
        # Centroid rather than argmax: with only a dozen dyadic levels, the
        # scale carrying the most variance is too coarsely quantised to move
        # between books that genuinely differ. The centroid is continuous.
        features["wavelet_scale_centroid"] = float(np.sum(shares * np.log2(scale_widths)))
        # Where the variance sits: below ~64 tokens is sentence-level texture,
        # above is passage-level structure.
        features["wavelet_coarse_share"] = float(np.sum(shares[scale_widths >= 64]))
    else:
        features |= dict.fromkeys(
            ("wavelet_scale_entropy", "wavelet_scale_centroid", "wavelet_coarse_share"),
            float("nan"),
        )

    grid = scale_position_energy(series, tokens_per_point=tokens_per_point)
    if grid.size:
        per_scale = grid.mean(axis=1)
        per_position = grid.mean(axis=0)
        features["cwt_scale_entropy"] = _entropy(per_scale)
        # How unevenly energy is spread along the book: a book whose information
        # density is organised the same way throughout scores near zero.
        features["cwt_position_entropy"] = _entropy(per_position)
        features["cwt_energy_cv"] = float(np.std(per_position) / np.mean(per_position))
        features |= mix_features(grid)
    else:
        features |= dict.fromkeys(
            (
                "cwt_scale_entropy",
                "cwt_position_entropy",
                "cwt_energy_cv",
                "cwt_mix_dispersion",
                "cwt_mix_drift",
                "cwt_mix_turnover",
            ),
            float("nan"),
        )

    return features
