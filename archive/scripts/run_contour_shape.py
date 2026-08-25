"""The contour as a function, rather than as three hand-cut slopes.

The contour is the one representation that has survived controls and survived
within authors. Everything tested from it so far is a scalar chosen in advance
— the slope over the whole book, the slope over its first third — and the fact
that ``contour_slope_early`` is significant while ``contour_slope_middle`` is
not says the information sits somewhere in particular without saying where.

Here each book's contour goes in as a block of spline coefficients, so the fit
estimates a coefficient function over position. Where in a book the shape
matters becomes an output instead of a choice.

Two normalisations, because they ask different questions. Centring each contour
removes the book's mean surprisal, which is already known to
relate to popularity; dividing by its spread as well removes the variance too,
leaving shape alone.
"""

from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from novel_popularity.analysis import DEFAULT_CONTROLS
from novel_popularity.config import ensure_dir, output_dir
from novel_popularity.features.profile import N_BASIS, coefficient_function, project, spline_basis
from novel_popularity.pipeline import load_contours
from novel_popularity.prediction import compare_feature_sets

plt.switch_backend("Agg")
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

CENTRED = [f"contour_centred_{i}" for i in range(N_BASIS)]
SHAPE = [f"contour_shape_{i}" for i in range(N_BASIS)]


def build(features: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    cache = ensure_dir(output_dir()) / "contours.npy"
    if cache.exists():
        contours = np.load(cache)
        logger.info("using cached contours %s", contours.shape)
    else:
        contours = load_contours(features)
        np.save(cache, contours)
        logger.info("built contours %s", contours.shape)

    basis = spline_basis(contours.shape[1])
    centred = contours - contours.mean(axis=1, keepdims=True)
    spread = contours.std(axis=1, keepdims=True)
    shape = np.divide(centred, spread, out=np.zeros_like(centred), where=spread > 0)

    frame = features.copy()
    frame[CENTRED] = project(centred, basis)
    frame[SHAPE] = project(shape, basis)
    return frame, basis


def display_beta(
    frame: pd.DataFrame, basis: np.ndarray, columns: list[str], outcome: str
) -> np.ndarray:
    """beta(p) from one ridge fit on the whole sample, to describe the fit only."""
    used = [*columns, *[c for c in DEFAULT_CONTROLS if c in frame.columns]]
    data = frame[[*used, outcome]].dropna().astype(float)
    design = data[used].to_numpy()
    spread = design.std(axis=0)
    spread[spread == 0] = 1.0
    standardised = (design - design.mean(axis=0)) / spread
    target = data[outcome].to_numpy()
    weights = np.linalg.solve(
        standardised.T @ standardised + 10.0 * np.eye(standardised.shape[1]),
        standardised.T @ (target - target.mean()),
    )
    return coefficient_function(weights[: len(columns)] / spread[: len(columns)], basis)


def main() -> None:
    features = pd.read_parquet(output_dir() / "pilot_features.parquet")
    frame, basis = build(features)

    scalars = [c for c in frame.columns if c.startswith("contour_") and c.endswith("_excess")]
    logger.info("%d existing contour scalars", len(scalars))
    sets = {
        "metadata": [c for c in DEFAULT_CONTROLS if c in frame.columns],
        "metadata+contour scalars": [*DEFAULT_CONTROLS, *scalars],
        "metadata+contour centred": [*DEFAULT_CONTROLS, *CENTRED],
        "metadata+contour shape": [*DEFAULT_CONTROLS, *SHAPE],
    }

    for within in (False, True):
        label = "within author" if within else "between books"
        print(f"\n=== log_ratings_count, {label} ===")
        print(
            compare_feature_sets(
                frame, sets, outcome="log_ratings_count", within_group=within
            ).to_string(index=False)
        )

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for panel, (columns, name) in enumerate([(CENTRED, "centred"), (SHAPE, "shape")]):
        beta = display_beta(frame, basis, columns, "log_ratings_count")
        axes[panel].plot(np.linspace(0.0, 1.0, len(beta)), beta, lw=2, color="crimson")
        axes[panel].axhline(0.0, color="grey", lw=0.9)
        axes[panel].set_title(f"beta(p), contour {name}", fontsize=10)
        axes[panel].set_xlabel("position in book")
        axes[panel].set_ylabel("effect on log_ratings_count")
        axes[panel].grid(alpha=0.3)
    figure.tight_layout()
    path = ensure_dir(output_dir() / "figures") / "contour_beta.png"
    figure.savefig(path, dpi=140)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
