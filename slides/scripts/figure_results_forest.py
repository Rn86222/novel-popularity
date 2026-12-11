"""Slide 7: what each feature block adds, for both outcomes.

Two panels on one x-axis. Sharing the axis is the whole point: the claim is that
the left panel has a bar clear of zero and the right panel does not, and separate
scales would make that a difference in drawing rather than in the data. Rows are
in the same order in both panels so a comparison is a horizontal glance.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from novel_popularity.config import output_dir

FIGURES = Path(__file__).resolve().parents[1] / "figures"

INK = "#1f3b57"
ACCENT = "#c44536"
MUTED = "#9aa5b1"

# Top to bottom, matching the three model rows on slide 6.
ROWS: tuple[tuple[str, str, str], ...] = (
    ("+ level", "metadata", "metadata+mean_and_spread"),
    ("+ shape", "metadata", "metadata+temporal"),
    ("+ shape (level already in)", "metadata+mean_and_spread", "metadata+mean_and_spread+temporal"),
)
PANELS: tuple[tuple[str, str], ...] = (
    ("average rating", "rating_shrunk"),
    ("readership", "log_ratings_count"),
)


@dataclass(frozen=True)
class Estimate:
    """One comparison: the gain over a baseline and its interval."""

    label: str
    gain: float
    low: float
    high: float

    @property
    def clears_zero(self) -> bool:
        return self.low > 0.0 or self.high < 0.0


def read_estimates(table: pd.DataFrame, outcome: str) -> list[Estimate]:
    rows = []
    for label, baseline, feature_set in ROWS:
        match = table[
            (table["outcome"] == outcome)
            & (table["baseline"] == baseline)
            & (table["feature_set"] == feature_set)
        ]
        if match.empty:
            raise SystemExit(f"no row for {outcome} / {baseline} / {feature_set}")
        row = match.iloc[0]
        rows.append(
            Estimate(
                label,
                float(row["gain_over_baseline"]),
                float(row["gain_ci_low"]),
                float(row["gain_ci_high"]),
            )
        )
    return rows


def draw(table: pd.DataFrame, stem: Path) -> list[tuple[str, Estimate]]:
    panels = [(title, read_estimates(table, outcome)) for title, outcome in PANELS]
    span = [e for _, rows in panels for e in rows]
    margin = 0.15 * (max(e.high for e in span) - min(e.low for e in span))
    limits = (min(e.low for e in span) - margin, max(e.high for e in span) + margin)

    figure, axes = plt.subplots(1, 2, figsize=(7.6, 2.1), sharex=True, sharey=True)
    for axis, (title, rows) in zip(axes, panels, strict=True):
        axis.axvline(0.0, color="#c8ccd0", linewidth=1.0, zorder=0)
        for index, estimate in enumerate(rows):
            y = len(rows) - 1 - index
            colour = ACCENT if estimate.clears_zero else MUTED
            axis.plot([estimate.low, estimate.high], [y, y], color=colour, linewidth=2.0)
            axis.plot([estimate.gain], [y], "o", color=colour, markersize=5)
        axis.set_title(title, fontsize=10, loc="left")
        axis.set_xlim(*limits)
        axis.set_ylim(-0.6, len(rows) - 0.4)
        axis.set_yticks(np.arange(len(rows))[::-1], [e.label for e in rows], fontsize=9)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0)
    axes[0].tick_params(labelleft=True)
    figure.supxlabel("gain in held-out R² over the baseline", fontsize=9, color=INK)
    figure.tight_layout()
    stem.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".svg"):
        figure.savefig(stem.with_suffix(suffix), dpi=200)
    plt.close(figure)
    return [(title, e) for title, rows in panels for e in rows]


def newest_run() -> Path:
    candidates = sorted((output_dir() / "scores").glob("*/power_observed_noauthor.csv"))
    if not candidates:
        raise SystemExit(f"no power_observed_noauthor.csv under {output_dir() / 'scores'}")
    return candidates[-1].parent


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=None, help="scoring run directory; defaults to the newest")
    parser.add_argument("--out", default=str(FIGURES / "slide07_results_forest"))
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    run = Path(arguments.run) if arguments.run else newest_run()
    table = pd.read_csv(run / "power_observed_noauthor.csv")
    stem = Path(arguments.out)
    print(f"run {run}")
    for title, estimate in draw(table, stem):
        mark = "  <- clears zero" if estimate.clears_zero else ""
        print(
            f"  {title:15} {estimate.label:28} {estimate.gain:+.4f} "
            f"[{estimate.low:+.4f}, {estimate.high:+.4f}]{mark}"
        )
    print(f"wrote {stem.with_suffix('.png')}, {stem.with_suffix('.svg')}")


if __name__ == "__main__":
    main()
