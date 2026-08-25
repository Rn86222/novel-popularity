"""The contour effects, re-estimated where they are not diluted.

Raising the minimum rating count roughly doubles them — contour_slope_excess
runs +0.139 over the whole sample and +0.264 above a hundred ratings — so every
control ever applied to them was applied to a diluted effect. Genre in
particular was listed as the outstanding rival and never tested against them.

Genre uses shelf shares, never counts: a shelf's vote total rises with
readership, so controlling on it would control on the outcome.

Author centring is the harder test and the one that matters. A formulaic writer
who rises through their books and is widely read produces this association
between authors without anything in it being about a book's own shape.
"""

from __future__ import annotations

import logging

import pandas as pd

from novel_popularity.analysis import DEFAULT_CONTROLS, partial_effect, within_group_effect
from novel_popularity.config import output_dir
from novel_popularity.goodreads.genres import attach_genre_shares
from novel_popularity.prediction import compare_feature_sets

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

CONTOUR = ("contour_slope_excess", "contour_slope_early_excess", "contour_std_excess")
MEAN_AND_SPREAD = ("mean", "std", "coefficient_of_variation")
"""The mean of the surprisal series, its spread, and their ratio.

Named for what they are. These were called "level" here and "水準" in the
documents, which is not a term for them: level effect already means
something else in econometrics — a shift in a series against a change in its
trend — and a reader has to guess. They are statistics of the distribution of
surprisal values, unchanged by shuffling the book."""
FLOORS = (0, 10, 100)
OUTCOME = "log_ratings_count"


def main() -> None:
    frame = pd.read_parquet(output_dir() / "pilot_features.parquet")
    frame, genres = attach_genre_shares(frame)

    for floor in FLOORS:
        eligible = frame[frame["ratings_count"] >= floor]
        print(f"\n=== {OUTCOME}, ratings_count >= {floor} ({len(eligible)} books) ===")
        rows = []
        for feature in (*CONTOUR, *MEAN_AND_SPREAD):
            plain = partial_effect(eligible, feature, OUTCOME, DEFAULT_CONTROLS)
            with_genre = partial_effect(eligible, feature, OUTCOME, (*DEFAULT_CONTROLS, *genres))
            inside = within_group_effect(eligible, feature, OUTCOME, (*DEFAULT_CONTROLS, *genres))
            rows.append(
                {
                    "feature": feature,
                    "controls only": f"{plain['coefficient']:+.4f} ({plain['p']:.1e})",
                    "+genre": f"{with_genre['coefficient']:+.4f} ({with_genre['p']:.1e})",
                    "within author +genre": f"{inside['coefficient']:+.4f} ({inside['p']:.1e})",
                }
            )
        print(pd.DataFrame(rows).to_string(index=False))

    print("\n\n=== held-out prediction against a genre-aware baseline ===")
    sets = {
        "metadata+genre": [*DEFAULT_CONTROLS, *genres],
        "metadata+genre+contour": [*DEFAULT_CONTROLS, *genres, *CONTOUR],
        "metadata+genre+mean_and_spread": [*DEFAULT_CONTROLS, *genres, *MEAN_AND_SPREAD],
        "metadata+genre+both": [*DEFAULT_CONTROLS, *genres, *CONTOUR, *MEAN_AND_SPREAD],
    }
    for floor in FLOORS:
        eligible = frame[frame["ratings_count"] >= floor]
        for within in (False, True):
            label = "within author" if within else "between books"
            print(f"\n{OUTCOME}, floor {floor}, {label}")
            print(
                compare_feature_sets(
                    eligible,
                    sets,
                    outcome=OUTCOME,
                    baseline="metadata+genre",
                    within_group=within,
                ).to_string(index=False)
            )


if __name__ == "__main__":
    main()
