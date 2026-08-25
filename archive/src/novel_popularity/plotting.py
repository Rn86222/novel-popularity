"""Figures for the pilot.

The point of plotting contours by popularity group is to see whether a
difference exists at all before any modelling. Confidence bands are drawn
because a mean contour over a few dozen books looks convincing whether or not
the difference survives sampling noise.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd

from novel_popularity.config import ensure_dir, output_dir

# Figures are written to disk from batch jobs; never try to open a window.
plt.switch_backend("Agg")

logger = logging.getLogger(__name__)


def plot_mean_contours(
    contours: npt.NDArray[np.float64],
    groups: pd.Series,
    *,
    title: str = "Mean surprisal contour by popularity",
    filename: str = "mean_contours.png",
) -> Path:
    """Mean contour per popularity group, with standard-error bands.

    Args:
        contours: One row per book, one column per position bin.
        groups: Group label per book, aligned with ``contours`` rows.
    """
    if contours.shape[0] != len(groups):
        raise ValueError(f"{contours.shape[0]} contours but {len(groups)} group labels")

    positions = np.linspace(0.0, 1.0, contours.shape[1])
    figure, axis = plt.subplots(figsize=(9, 5))

    for label in sorted(pd.unique(groups.dropna())):
        rows = contours[(groups == label).to_numpy()]
        if rows.shape[0] < 2:
            continue
        mean = rows.mean(axis=0)
        standard_error = rows.std(axis=0, ddof=1) / np.sqrt(rows.shape[0])
        axis.plot(positions, mean, label=f"{label} (n={rows.shape[0]})", linewidth=1.8)
        axis.fill_between(positions, mean - standard_error, mean + standard_error, alpha=0.2)

    axis.set_xlabel("Position in book (normalised)")
    axis.set_ylabel("Mean surprisal (nats)")
    axis.set_title(title)
    axis.legend(title="Popularity quantile")
    axis.grid(alpha=0.3)
    figure.tight_layout()

    path = ensure_dir(output_dir() / "figures") / filename
    figure.savefig(path, dpi=150)
    plt.close(figure)
    logger.info("wrote %s", path)
    return path


def plot_feature_against_popularity(
    frame: pd.DataFrame,
    feature: str,
    outcome: str = "log_ratings_count",
    *,
    filename: str | None = None,
) -> Path:
    """Scatter one feature against popularity, with a least-squares line."""
    data = frame[[feature, outcome]].dropna()
    figure, axis = plt.subplots(figsize=(6, 5))
    axis.scatter(data[feature], data[outcome], alpha=0.6, s=22)

    if len(data) >= 2 and data[feature].std() > 0:
        slope, intercept = np.polyfit(data[feature], data[outcome], 1)
        line = np.linspace(data[feature].min(), data[feature].max(), 100)
        axis.plot(line, slope * line + intercept, color="crimson", linewidth=1.5)

    axis.set_xlabel(feature)
    axis.set_ylabel(outcome)
    axis.set_title(f"{feature} vs {outcome} (n={len(data)})")
    axis.grid(alpha=0.3)
    figure.tight_layout()

    path = ensure_dir(output_dir() / "figures") / (filename or f"{feature}_vs_{outcome}.png")
    figure.savefig(path, dpi=150)
    plt.close(figure)
    logger.info("wrote %s", path)
    return path


def plot_binned_shapes(
    shapes: list[pd.DataFrame],
    curvatures: dict[str, dict[str, float]],
    *,
    outcome: str = "log_ratings_count",
    filename: str = "binned_shapes.png",
) -> Path:
    """One panel per feature: binned means, the straight line, and the quadratic.

    The straight line is what the prediction model is limited to seeing. Drawing
    it against the bin means is the whole point — a gap between the two is the
    part of the relation that a linear fit reports as absent.

    Args:
        shapes: One frame per feature, as returned by ``analysis.binned_shape``.
        curvatures: Feature name to ``analysis.curvature_test`` output.
    """
    if not shapes:
        raise ValueError("no shapes to plot")

    columns = min(3, len(shapes))
    rows = int(np.ceil(len(shapes) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(5.2 * columns, 4.2 * rows), squeeze=False)

    for index, shape in enumerate(shapes):
        axis = axes[index // columns][index % columns]
        name = str(shape["feature_name"].iloc[0])
        x = shape["feature_mean"].to_numpy(dtype=float)
        y = shape["outcome_mean"].to_numpy(dtype=float)

        axis.errorbar(x, y, yerr=shape["outcome_se"], fmt="o", capsize=3, color="#1f77b4")
        grid = np.linspace(x.min(), x.max(), 200)
        axis.plot(
            grid,
            np.polyval(np.polyfit(x, y, 1), grid),
            color="crimson",
            linewidth=1.5,
            label="linear",
        )
        axis.plot(
            grid,
            np.polyval(np.polyfit(x, y, 2), grid),
            color="seagreen",
            linewidth=1.5,
            linestyle="--",
            label="quadratic",
        )
        axis.axhline(0.0, color="grey", linewidth=0.8, alpha=0.6)

        curvature = curvatures.get(name, {})
        p = curvature.get("p_quadratic", float("nan"))
        axis.set_title(
            f"{name}\nquadratic p = {p:.3f}  (n={int(curvature.get('n', 0))})", fontsize=10
        )
        axis.set_xlabel(f"{name} (controls removed)", fontsize=9)
        axis.set_ylabel(f"{outcome} (controls removed)", fontsize=9)
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)

    for empty in range(len(shapes), rows * columns):
        axes[empty // columns][empty % columns].axis("off")

    figure.tight_layout()
    path = ensure_dir(output_dir() / "figures") / filename
    figure.savefig(path, dpi=150)
    plt.close(figure)
    logger.info("wrote %s", path)
    return path
