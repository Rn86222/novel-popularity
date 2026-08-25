"""Re-run the prediction comparison where the effects are actually larger.

Sweeping the minimum rating count showed the contour effects are not diluted by
the barely-rated books — they are *concentrated* away from them.
``contour_slope_excess`` runs +0.139 over the whole sample and +0.264 among
books with a hundred ratings or more, and ``contour_slope_early_excess`` doubles
the same way.

Every prediction comparison in this project was run at floor zero. If half the
sample carries a diluted version of the signal, that is the wrong place to have
tested. Fewer books also means a wider interval, so this is not a free
improvement and the two effects have to be weighed against each other rather
than assumed.
"""

from __future__ import annotations

import logging

import pandas as pd

from novel_popularity.analysis import DEFAULT_CONTROLS
from novel_popularity.config import output_dir
from novel_popularity.prediction import compare_feature_sets

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

FLOORS = (0, 10, 30, 100)
CONTOUR = ("contour_slope_excess", "contour_slope_early_excess", "contour_std_excess")
MEAN_AND_SPREAD = ("mean", "std", "coefficient_of_variation")
"""The mean of the surprisal series, its spread, and their ratio.

Named for what they are. These were called "level" here and "水準" in the
documents, which is not a term for them: level effect already means
something else in econometrics — a shift in a series against a change in its
trend — and a reader has to guess. They are statistics of the distribution of
surprisal values, unchanged by shuffling the book."""


def main() -> None:
    frame = pd.read_parquet(output_dir() / "pilot_features.parquet")
    contour_all = [c for c in frame.columns if c.startswith("contour_") and c.endswith("_excess")]

    sets = {
        "metadata": list(DEFAULT_CONTROLS),
        "metadata+contour 3": [*DEFAULT_CONTROLS, *CONTOUR],
        "metadata+contour all": [*DEFAULT_CONTROLS, *contour_all],
        "metadata+mean_and_spread": [*DEFAULT_CONTROLS, *MEAN_AND_SPREAD],
        "metadata+both": [*DEFAULT_CONTROLS, *CONTOUR, *MEAN_AND_SPREAD],
    }

    for outcome in ("log_ratings_count", "average_rating"):
        for floor in FLOORS:
            eligible = frame[frame["ratings_count"] >= floor]
            print(f"\n=== {outcome}, ratings_count >= {floor} ({len(eligible)} books) ===")
            print(compare_feature_sets(eligible, sets, outcome=outcome).to_string(index=False))


if __name__ == "__main__":
    main()
