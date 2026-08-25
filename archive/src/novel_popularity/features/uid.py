"""Deviation from uniform information density, as a function of scale.

Unlike the other feature modules this one is derived from a claim rather than
assembled from what a time series library offers. The Uniform Information
Density hypothesis holds that processing cost is *convex* in surprisal — one
spike costs more than two moderate values summing to the same — so for a fixed
total information, cost is least when the density is even. What follows is that
the quantity to measure is how far a book departs from evenness.

The theory does not say at what grain. In psycholinguistics UID is a claim about
neighbouring words, where the cost is a working-memory cost; extending it to
chapters is an extrapolation, not a prediction. So the measurement is made a
*function of scale*, which turns the extrapolation into something that can fail:
if the association with readership is UID, it should be strongest where the
theory applies and fade as the window widens.

Scales are fixed in tokens, identical for every book. Letting each book use the
scales its length affords is how the multiscale features ended up measuring
length instead (see docs/FINDINGS.md).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

Series = npt.NDArray[np.float64]

DEFAULT_SCALES: tuple[int, ...] = (32, 128, 512, 2_048, 8_192)
"""Token counts at which evenness is assessed, spanning a sentence or two up to
a chapter. Held the same for every book."""

MIN_BLOCKS = 8
"""Windows a book must fit before its evenness at that scale is reported.

The measure is a variance across windows, and a variance of four numbers is
mostly noise: independent draws score -1.7 at a scale that leaves four windows,
which would read as a book far more even than chance. Books too short for a
scale are missing there rather than estimated badly."""

DEFAULT_COST_EXPONENT = 1.25
"""Convexity of the processing cost. Any exponent above 1 encodes the claim;
1.25 is the value used in the UID literature when one is stated at all, and the
measure it produces is reported alongside the exponent rather than as a constant
of nature."""


def block_means(series: Series, scale: int) -> Series:
    """Mean surprisal in consecutive non-overlapping windows of ``scale`` tokens.

    A trailing partial window is dropped rather than padded: its mean rests on
    fewer tokens and so is more variable, which the measure below would read as
    unevenness in the text.
    """
    if scale < 1:
        raise ValueError(f"scale must be positive, got {scale}")
    usable = (series.shape[0] // scale) * scale
    if usable < scale:
        raise ValueError(f"a series of {series.shape[0]} holds no window of {scale}")
    return series[:usable].reshape(-1, scale).mean(axis=1)


def nonuniformity(series: Series, scale: int) -> float:
    """How much less even the book is at ``scale`` than chance would make it.

    Block means vary even when nothing is organised: averaging ``scale``
    independent draws leaves variance ``sigma^2 / scale``. The measure is the log
    ratio of the observed variance of block means to that null, so zero means
    "no more uneven than a shuffle of the same values" and positive means
    information is clumped at this scale.

    The null carries the finite-population correction, since the blocks partition
    one fixed series rather than being drawn from an infinite pool; without it
    the measure drifts upward as ``scale`` approaches the length of the book.
    """
    n = series.shape[0]
    if n < MIN_BLOCKS * scale:
        raise ValueError(
            f"a series of {n} leaves fewer than {MIN_BLOCKS} windows of {scale}, "
            "too few for the variance across them to mean anything"
        )
    means = block_means(series, scale)
    used = means.shape[0] * scale
    expected = float(series[:used].var(ddof=1)) / scale * (used - scale) / (used - 1)
    observed = float(means.var(ddof=1))
    if not expected > 0 or not observed > 0:
        return float("nan")
    return float(np.log(observed / expected))


def convex_cost_excess(series: Series, exponent: float = DEFAULT_COST_EXPONENT) -> float:
    """Excess processing cost from unevenness, under a convex cost.

    ``mean(s**k) - mean(s)**k`` for ``k > 1`` is exactly the penalty Jensen's
    inequality charges for spreading a fixed total unevenly, and is zero only for
    a perfectly flat series. It is order-invariant by construction — the claim it
    encodes is about the *distribution* of density, not its arrangement — so it
    belongs beside the scale-resolved measures rather than replacing them.
    """
    if exponent <= 1:
        raise ValueError(f"a cost exponent of {exponent} is not convex")
    positive = np.clip(series, 0.0, None)
    return float(np.mean(positive**exponent) - float(np.mean(positive)) ** exponent)


def uid_features(
    series: Series,
    scales: tuple[int, ...] = DEFAULT_SCALES,
    exponent: float = DEFAULT_COST_EXPONENT,
) -> dict[str, float]:
    """Every UID measure for one book, named by the scale it was taken at."""
    features = {"uid_convex_cost": convex_cost_excess(series, exponent)}
    for scale in scales:
        try:
            features[f"uid_nonuniformity_{scale}"] = nonuniformity(series, scale)
        except ValueError:
            # Too short for this window. Recorded as missing rather than as zero,
            # which would read as a perfectly even book.
            features[f"uid_nonuniformity_{scale}"] = float("nan")
    return features
