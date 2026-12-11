"""Slide 8: how often an effect of known size is found.

The curve is the claim's boundary drawn out. A single number would say what can
be ruled out; the falloff to its left says what cannot. There is no 0.8 line: the
slide reports a measured point rather than the conventional threshold, and
drawing the convention would invite the question of who chose it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from novel_popularity.config import output_dir

FIGURES = Path(__file__).resolve().parents[1] / "figures"

INK = "#1f3b57"
ACCENT = "#c44536"

# The comparison the analysis is calibrated for: shape added on top of level.
BASELINE = "metadata+mean_and_spread"
PLANTED_IN = "temporal"
OUTCOMES: tuple[tuple[str, str, str], ...] = (
    ("rating_shrunk", "average rating", INK),
    ("log_ratings_count", "readership", "#7b8794"),
)

# Level's observed gain over metadata, from power_observed_noauthor.csv.
LEVEL_GAIN = 0.0327


def draw(curve: pd.DataFrame, stem: Path) -> pd.DataFrame:
    rows = curve[(curve["baseline"] == BASELINE) & (curve["planted_in"] == PLANTED_IN)]
    figure, axis = plt.subplots(figsize=(7.6, 2.3))
    axis.axvline(LEVEL_GAIN, color="#c8ccd0", linewidth=1.0, zorder=0)
    for outcome, label, colour in OUTCOMES:
        series = rows[rows["outcome"] == outcome].sort_values("planted_gain")
        axis.plot(
            series["planted_gain"], series["power"], "o-", color=colour, markersize=4, label=label
        )
    axis.set_xlim(0.0, 0.042)
    axis.set_ylim(0.0, 1.03)
    axis.set_yticks([0.0, 1.0], ["0", "100"])
    axis.set_xlabel("size of the effect planted in the shape block", fontsize=9, color=INK)
    axis.set_ylabel("times found\nout of 100", fontsize=9, color=INK)
    axis.annotate(
        "93 out of 100",
        xy=(0.030, 0.93),
        xytext=(0.031, 0.62),
        fontsize=9,
        color=ACCENT,
        arrowprops={"arrowstyle": "-", "color": ACCENT, "linewidth": 0.8},
    )
    axis.legend(frameon=False, fontsize=9, loc="upper left")
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    stem.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".svg"):
        figure.savefig(stem.with_suffix(suffix), dpi=200)
    plt.close(figure)
    return rows


def newest_run() -> Path:
    candidates = sorted((output_dir() / "scores").glob("*/power_curve_noauthor.csv"))
    if not candidates:
        raise SystemExit(f"no power_curve_noauthor.csv under {output_dir() / 'scores'}")
    return candidates[-1].parent


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=None, help="scoring run directory; defaults to the newest")
    parser.add_argument("--out", default=str(FIGURES / "slide08_detection_rate"))
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    run = Path(arguments.run) if arguments.run else newest_run()
    curve = pd.read_csv(run / "power_curve_noauthor.csv")
    stem = Path(arguments.out)
    rows = draw(curve, stem)
    print(f"run {run}")
    for outcome, label, _ in OUTCOMES:
        series = rows[rows["outcome"] == outcome].sort_values("planted_gain")
        printed = ", ".join(
            f"{g:.3f}:{p:.2f}" for g, p in zip(series["planted_gain"], series["power"], strict=True)
        )
        print(f"  {label:15} {printed}")
    print(f"wrote {stem.with_suffix('.png')}, {stem.with_suffix('.svg')}")


if __name__ == "__main__":
    main()
