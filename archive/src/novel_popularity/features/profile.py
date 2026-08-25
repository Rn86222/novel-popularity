"""The book as a curve: long-range variation against position, kept as a function.

Every other feature in this package answers a question about a book with one
number. That is the wrong shape for a claim about *where* in a book something
happens — a slope through the curve assumes the shape it is supposed to be
measuring, and a dispersion around its mean cannot see position at all.

Here a book is a profile: how much of its information variation is long-range,
at each point from beginning to end. Books are compared as curves, projected
onto a small spline basis so that a regression estimates a coefficient
*function* over position rather than a single weight. Where the effect sits in
the book then comes out of the fit instead of being assumed by the summary.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.interpolate import BSpline

from novel_popularity.features.multiscale import TOKENS_PER_POINT, scale_position_energy

Series = npt.NDArray[np.float64]
Matrix = npt.NDArray[np.float64]

COARSE_FROM_TOKENS = 500.0
"""Wavelet scales at or above this span count as long-range. Passage length
rather than sentence length: the fine rows of the grid are known to be white."""

EDGE_TRIM = 0.05
"""Fraction dropped from each end. A wavelet at the coarsest scale reaches past
the ends of the series and picks up the padding, so both edges read high in
every book regardless of its content. Keeping them would let an artefact that
is identical across books drive the shape of the curve."""

N_BASIS = 8
SPLINE_DEGREE = 3


def coarse_share_profile(
    series: Series, *, coarse_from_tokens: float = COARSE_FROM_TOKENS, trim: float = EDGE_TRIM
) -> Series:
    """Long-range energy at each position, as a multiple of this book's own average.

    Dividing by the book's own mean is what separates this from the level
    effects. Raw wavelet energy scales with the variance of the surprisal
    series, and that variance is already known to track how widely a book is
    read, so an unnormalised profile would restate a known result in a new
    shape. What is left after dividing is arrangement: whether the long-range
    variation is spread evenly through the book or concentrated in part of it.

    Returns an empty array when the series is too short for the grid.
    """
    grid = scale_position_energy(series)
    if not grid.size:
        return np.empty(0)

    spans = np.geomspace(2, 32, grid.shape[0]) * TOKENS_PER_POINT
    coarse = grid[spans >= coarse_from_tokens].sum(axis=0)

    lo = round(trim * coarse.shape[0])
    hi = coarse.shape[0] - lo
    kept = coarse[lo:hi]
    mean = float(kept.mean())
    return kept / mean if mean > 0 else np.empty(0)


def spline_basis(n_points: int, *, n_basis: int = N_BASIS, degree: int = SPLINE_DEGREE) -> Matrix:
    """B-spline design matrix on ``n_points`` evenly spaced positions in [0, 1].

    The basis is what makes the regression tractable and honest at once: a
    profile has as many points as the grid has columns, far too many to fit
    freely against this many books, and fitting each point on its own would also
    ignore that neighbouring positions in a book are not independent. Projecting
    onto a handful of smooth functions imposes only that the effect varies
    smoothly along the book, not where it lies.
    """
    if n_basis <= degree:
        raise ValueError(f"{n_basis} basis functions is too few for degree {degree}")

    interior = np.linspace(0.0, 1.0, n_basis - degree + 1)[1:-1]
    knots = np.concatenate([np.zeros(degree + 1), interior, np.ones(degree + 1)])
    positions = np.linspace(0.0, 1.0, n_points)
    return np.asarray(BSpline.design_matrix(positions, knots, degree).todense(), dtype=np.float64)


def project(profiles: Matrix, basis: Matrix) -> Matrix:
    """Least-squares coefficients of each profile on the basis, one row per book."""
    if profiles.shape[1] != basis.shape[0]:
        raise ValueError(f"profiles have {profiles.shape[1]} points, basis has {basis.shape[0]}")
    coefficients, *_ = np.linalg.lstsq(basis, profiles.T, rcond=None)
    return np.asarray(coefficients.T, dtype=np.float64)


def coefficient_function(weights: Series, basis: Matrix) -> Series:
    """Rebuild β(p) over position from the weights fitted on basis coefficients."""
    if weights.shape[0] != basis.shape[1]:
        raise ValueError(f"{weights.shape[0]} weights for {basis.shape[1]} basis functions")
    return np.asarray(basis @ weights, dtype=np.float64)
