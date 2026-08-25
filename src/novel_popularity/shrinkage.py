"""Estimate a book's rating from a noisy average and the count behind it.

An average over three ratings and one over three hundred thousand are not the
same measurement, and this corpus spans both. Each observed mean is pulled toward
the population mean in proportion to how little is behind it,

    theta_i = (n_i * x_i + m * mu) / (n_i + m)

with ``m`` the ratio of within-book to between-book variance. Both variances are
identified without the per-star histogram this dump lacks, by regressing squared
deviations from the population mean on ``1/n``.

This replaces the ratings floor: no threshold to choose, and every book stays in.
It cannot make raters a random sample — a rating tracks experience against
expectation, and expectation rises with reputation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

logger = logging.getLogger(__name__)

Vector = npt.NDArray[np.float64]

N_ITERATIONS = 5
"""Fixed-point passes over (mu, m). The population mean should be the mean of the
*true* book means, which needs the weights, which need the mean. Converges in a
handful of passes; the count is fixed rather than a tolerance so the result does
not depend on where the loop happened to stop."""


@dataclass(frozen=True)
class Components:
    """Variance components behind the shrinkage weight."""

    within: float
    """Variance of individual ratings around their book's own mean."""

    between: float
    """Variance of true book means around the population mean."""

    population_mean: float

    @property
    def pseudo_count(self) -> float:
        """``m``: the number of ratings at which observation and prior weigh equally."""
        return self.within / self.between if self.between > 0 else float("inf")


def variance_components(
    mean: Vector, count: Vector, *, n_iterations: int = N_ITERATIONS
) -> Components:
    """Split the spread of observed means into sampling noise and real differences.

    Fitted by moments on the squared deviations against ``1/n``. Books with one
    rating carry the most weight in identifying the within-book variance, since
    that is where the sampling term dominates.
    """
    usable = np.isfinite(mean) & np.isfinite(count) & (count > 0)
    if usable.sum() < 3:
        raise ValueError(f"{int(usable.sum())} usable books is too few to split the variance")

    observed, n = mean[usable].astype(np.float64), count[usable].astype(np.float64)
    inverse = 1.0 / n
    design = np.column_stack([np.ones_like(inverse), inverse])

    mu = float(observed.mean())
    within, between = 1.0, 0.1
    for _ in range(n_iterations):
        coefficients, *_ = np.linalg.lstsq(design, (observed - mu) ** 2, rcond=None)
        between = max(float(coefficients[0]), 1e-9)
        within = max(float(coefficients[1]), 1e-9)
        weights = n / (n + within / between)
        mu = float(np.average(observed, weights=weights))

    logger.info(
        "within %.4f, between %.4f, pseudo-count %.1f, population mean %.4f",
        within,
        between,
        within / between,
        mu,
    )
    return Components(within=within, between=between, population_mean=mu)


def shrink(mean: Vector, count: Vector, components: Components) -> Vector:
    """Posterior mean per book. NaN where the observed mean is missing."""
    n = np.where(np.isfinite(count), count, 0.0).astype(np.float64)
    m = components.pseudo_count
    pulled = (n * np.nan_to_num(mean) + m * components.population_mean) / (n + m)
    return np.asarray(np.where(np.isfinite(mean) & (n > 0), pulled, np.nan), dtype=np.float64)


def reliability(count: Vector, components: Components) -> Vector:
    """``n / (n + m)``: how much of each estimate comes from its own ratings.

    Usable as a regression weight. A book at reliability 0.1 is nine parts prior
    and contributes almost nothing about itself, and weighting by this is the
    principled version of what a rating floor does by fiat.
    """
    n = np.where(np.isfinite(count), count, 0.0).astype(np.float64)
    return np.asarray(n / (n + components.pseudo_count), dtype=np.float64)
