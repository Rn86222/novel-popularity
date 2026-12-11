"""Slide 2: two books with the same mean surprisal and opposite contours.

The slide has to install the level/shape distinction, so the figure shows a shape
difference that survives a matched level. The default panels are drawn, not
measured: at 40 bins a real contour is jagged enough that the trend competes with
the noise, and this slide is a definition rather than a result. The shape of the
drawing is taken from the run all the same — the noise amplitude below is the
median detrended spread of real 40-bin contours, and ``--from-run`` plots real
books through the same code.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd

from novel_popularity.config import output_dir
from novel_popularity.features import LEADING_TRIM
from novel_popularity.features.contour import resample_to_bins
from novel_popularity.surprisal.types import ScoredDocument

FIGURES = Path(__file__).resolve().parents[1] / "figures"

# 100 bins is the feature grid; a slide is read from three metres away.
DISPLAY_BINS = 40

# Median detrended spread of 40-bin contours over 40 books of the 2026-08-22 run
# (IQR 0.111-0.175). Drawn panels wiggle as much as measured ones.
CONTOUR_NOISE = 0.136

# Corpus median mean surprisal, and a trend that clears the noise at slide size.
CORPUS_MEAN = 2.75
TREND_HALF_RANGE = 0.45

# Wide enough that a matched pair exists, tight enough to print one shared mean.
MAX_MEAN_GAP = 0.02

# Below this the trend is not visible at slide distance.
MIN_ABS_SLOPE = 0.4


@dataclass(frozen=True)
class Panel:
    """One panel: the curve to draw and the label above it."""

    label: str
    contour: npt.NDArray[np.float64]


def drawn_panels(n_bins: int, seed: int) -> tuple[Panel, Panel]:
    """One rising and one falling contour, with identical means by construction."""
    rng = np.random.default_rng(seed)
    positions = np.linspace(0.0, 1.0, n_bins)
    trend = TREND_HALF_RANGE * (2 * positions - 1)
    panels = []
    for label, direction in (("Book A", 1.0), ("Book B", -1.0)):
        values = direction * trend + rng.normal(0.0, CONTOUR_NOISE, n_bins)
        panels.append(Panel(label, values - values.mean() + CORPUS_MEAN))
    return panels[0], panels[1]


def load_contour(run: Path, gutenberg_id: int, n_bins: int) -> npt.NDArray[np.float64]:
    """Position-normalised contour, trimmed exactly as the features are."""
    document = ScoredDocument.load(run / "surprisal" / f"{gutenberg_id}.npz")
    return resample_to_bins(document.scored[LEADING_TRIM:].astype(np.float64), n_bins)


def measured_panels(run: Path, n_bins: int) -> tuple[Panel, Panel]:
    """The matched-level pair of real books whose contours differ most.

    Selection is by contour slope alone, so the figure cannot be steered by
    picking whichever books happened to look best.
    """
    table = pd.read_parquet(run / "pilot_features.parquet").dropna(subset=["mean", "contour_slope"])
    rising = table[table["contour_slope"] > MIN_ABS_SLOPE]
    falling = table[table["contour_slope"] < -MIN_ABS_SLOPE]
    best: tuple[float, pd.Series, pd.Series] | None = None
    for _, up in rising.iterrows():
        for _, down in falling[(falling["mean"] - up["mean"]).abs() < MAX_MEAN_GAP].iterrows():
            separation = float(up["contour_slope"] - down["contour_slope"])
            if best is None or separation > best[0]:
                best = (separation, up, down)
    if best is None:
        raise SystemExit(
            f"no pair with |Δmean| < {MAX_MEAN_GAP} and |slope| > {MIN_ABS_SLOPE} in {run}"
        )
    return tuple(  # type: ignore[return-value]  # two rows in, two panels out
        Panel(
            f"{row['title'][:52]} — {str(row['author']).split(',')[0]}",
            load_contour(run, int(row["gutenberg_id"]), n_bins),
        )
        for row in (best[1], best[2])
    )


def draw(top: Panel, bottom: Panel, stem: Path, *, drawn: bool) -> None:
    """Two stacked panels sharing both axes, with the shared mean marked."""
    values = np.concatenate([top.contour, bottom.contour])
    margin = 0.10 * float(values.max() - values.min())
    shared_mean = float(np.mean([top.contour.mean(), bottom.contour.mean()]))

    figure, axes = plt.subplots(2, 1, figsize=(6.4, 5.0), sharex=True, sharey=True)
    for axis, panel in zip(axes, (top, bottom), strict=True):
        axis.plot(np.linspace(0.0, 1.0, panel.contour.shape[0]), panel.contour, color="#1f3b57")
        axis.axhline(shared_mean, color="#c44536", linewidth=1.0, linestyle="--")
        axis.set_ylim(float(values.min()) - margin, float(values.max()) + margin)
        axis.set_ylabel("surprisal")
        axis.set_yticks([])
        axis.set_title(panel.label, fontsize=11, loc="left")
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].text(
        0.02,
        0.92,
        f"mean = {shared_mean:.2f} in both",
        transform=axes[0].transAxes,
        fontsize=10,
        va="top",
        color="#c44536",
    )
    axes[1].set_xlabel("position in the book")
    axes[1].set_xticks([0.0, 1.0], ["start", "end"])
    if drawn:
        figure.text(0.99, 0.01, "illustration", ha="right", fontsize=8, color="#8a8a8a")
    figure.tight_layout()
    stem.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".svg"):
        figure.savefig(stem.with_suffix(suffix), dpi=200)
    plt.close(figure)


def newest_run() -> Path:
    candidates = sorted((output_dir() / "scores").glob("*/pilot_features.parquet"))
    if not candidates:
        raise SystemExit(f"no feature table under {output_dir() / 'scores'}")
    return candidates[-1].parent


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-run",
        nargs="?",
        const="newest",
        default=None,
        help="plot real books instead: a scoring run directory, or no value for the newest",
    )
    parser.add_argument("--bins", type=int, default=DISPLAY_BINS)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--out", default=str(FIGURES / "slide02_level_shape"))
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    drawn = arguments.from_run is None
    if drawn:
        top, bottom = drawn_panels(arguments.bins, arguments.seed)
        source = f"drawn, seed {arguments.seed}"
    else:
        run = newest_run() if arguments.from_run == "newest" else Path(arguments.from_run)
        top, bottom = measured_panels(run, arguments.bins)
        source = str(run)

    stem = Path(arguments.out)
    draw(top, bottom, stem, drawn=drawn)
    print(f"source {source}")
    print(f"bins   {arguments.bins}")
    print(f"panels {top.label} / {bottom.label}")
    print(f"wrote  {stem.with_suffix('.png')}, {stem.with_suffix('.svg')}")


if __name__ == "__main__":
    main()
