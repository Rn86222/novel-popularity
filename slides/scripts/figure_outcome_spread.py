"""Slide 5: how much room each outcome leaves to explain.

Two panels, each making its own point against its own axis. Ratings are drawn
across the whole 1-5 range a reader could give, because the claim is that books
occupy a narrow part of it; drawing only the occupied part would show the
opposite. Readership is drawn on a log axis with counts as tick labels, because
the claim is that books differ by orders of magnitude. The two panels are not
compared to each other: their units differ, so their widths mean nothing side by
side.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from novel_popularity.config import output_dir
from novel_popularity.shrinkage import shrink, variance_components

FIGURES = Path(__file__).resolve().parents[1] / "figures"

INK = "#1f3b57"
ACCENT = "#c44536"

# The full range a Goodreads rating can take, not the range the books occupy.
RATING_LIMITS = (1.0, 5.0)


def newest_run() -> Path:
    candidates = sorted((output_dir() / "scores").glob("*/pilot_features.parquet"))
    if not candidates:
        raise SystemExit(f"no feature table under {output_dir() / 'scores'}")
    return candidates[-1].parent


def draw(features: pd.DataFrame, stem: Path) -> dict[str, float]:
    # The analysis predicts the shrunk rating and log readership, not the raw
    # columns, so the spread shown here is the spread of what is predicted.
    components = variance_components(
        features["average_rating"].to_numpy(), features["ratings_count"].to_numpy()
    )
    shrunk = shrink(
        features["average_rating"].to_numpy(), features["ratings_count"].to_numpy(), components
    )
    ratings = shrunk[np.isfinite(shrunk)]
    log_counts = features["log_ratings_count"].dropna().to_numpy(dtype=float)
    counts = np.expm1(log_counts)
    counts = counts[counts > 0]

    low, high = np.percentile(ratings, [25, 75])
    log_sd = float(np.std(log_counts, ddof=1))

    figure, (left, right) = plt.subplots(1, 2, figsize=(7.6, 2.3))

    left.hist(ratings, bins=np.linspace(*RATING_LIMITS, 81), color=INK)
    left.set_xlim(*RATING_LIMITS)
    left.axvspan(low, high, color=ACCENT, alpha=0.18)
    left.set_title("average rating (shrunk)", fontsize=10, loc="left")
    left.set_xlabel(f"half the books in {low:.1f}–{high:.1f}", fontsize=9, color=ACCENT)

    logs = np.log10(counts)
    right.hist(logs, bins=60, color=INK)
    ticks = np.arange(1, int(logs.max()) + 1)
    right.set_xticks(
        ticks, [f"{10**t:,.0f}".replace(",000,000", "M").replace(",000", "k") for t in ticks]
    )
    right.set_title("readership (people who rated it)", fontsize=10, loc="left")
    right.set_xlabel(
        f"one SD apart = {np.exp(log_sd):.0f}× as many ratings", fontsize=9, color=ACCENT
    )

    for axis in (left, right):
        axis.set_yticks([])
        axis.spines[["top", "right", "left"]].set_visible(False)
    figure.tight_layout()
    stem.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".svg"):
        figure.savefig(stem.with_suffix(suffix), dpi=200)
    plt.close(figure)

    return {
        "n_ratings": float(ratings.size),
        "mean_rating": float(ratings.mean()),
        "sd_rating": float(ratings.std(ddof=1)),
        "q25": float(low),
        "q75": float(high),
        "n_counts": float(counts.size),
        "log_sd": log_sd,
        "fold": float(np.exp(log_sd)),
    }


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=None, help="scoring run directory; defaults to the newest")
    parser.add_argument("--out", default=str(FIGURES / "slide05_outcome_spread"))
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    run = Path(arguments.run) if arguments.run else newest_run()
    features = pd.read_parquet(run / "pilot_features.parquet")
    stem = Path(arguments.out)
    stats = draw(features, stem)
    print(f"run   {run}")
    for name, value in stats.items():
        print(f"  {name:12} {value:,.3f}")
    print(f"wrote {stem.with_suffix('.png')}, {stem.with_suffix('.svg')}")


if __name__ == "__main__":
    main()
