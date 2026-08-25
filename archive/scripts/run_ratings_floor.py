"""Does the mean-and-spread effect survive dropping the barely-rated books?

The one robust association this project has is between the mean and spread of
surprisal and ``log1p(ratings_count)``. Among books with at least a hundred
ratings that association is rho = -0.018, p = 0.50 — nothing. If it lives only
while books with none or one rating are included, then what it describes is
whether a novel is in Goodreads at all, not how widely it is read, and the
headline result has to be restated.

Every surviving feature is swept, not just those two, because the same doubt
applies to all of them.
"""

from __future__ import annotations

import logging

import pandas as pd

from novel_popularity.analysis import PRIMARY_FEATURES, effect_by_ratings_floor
from novel_popularity.config import output_dir

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

FEATURES: tuple[str, ...] = (
    "mean",
    "std",
    "median",
    "coefficient_of_variation",
    "contour_slope_excess",
    "contour_std_excess",
    "contour_slope_early_excess",
    *PRIMARY_FEATURES,
)

OUTCOMES = ("log_ratings_count", "average_rating")


def main() -> None:
    frame = pd.read_parquet(output_dir() / "pilot_features.parquet")

    for outcome in OUTCOMES:
        print(f"\n=== {outcome}: coefficient (p) by minimum ratings_count ===")
        rows = []
        for feature in dict.fromkeys(FEATURES):
            if feature not in frame.columns:
                logger.warning("%s is missing", feature)
                continue
            swept = effect_by_ratings_floor(frame, feature, outcome)
            rows.append(
                {
                    "feature": feature,
                    **{
                        f"n>={int(r.floor)}": f"{r.coefficient:+.3f}" + ("*" if r.p < 0.05 else " ")
                        for r in swept.itertuples()
                    },
                }
            )
        table = pd.DataFrame(rows)
        print(table.to_string(index=False))

        sizes = effect_by_ratings_floor(frame, "mean", outcome)
        print(
            "books at each floor: "
            + ", ".join(f"{int(r.floor)}:{int(r.n)}" for r in sizes.itertuples())
        )
    print("\n* marks p < 0.05, uncorrected. Read the trend across a row, not any cell.")


if __name__ == "__main__":
    main()
