"""Do the surviving contour features describe the book or the grid?

The hundred-bin contour entered this project as an example in a planning note
and became the default. ``contour_argmin`` was dropped from the reporting when
this check showed its between-book ordering barely survived a move to 110 bins,
and the two features that now carry the result have never been put through it at
the sample they are estimated on.

Run on books above the rating floor, since that is where the effect is estimated
and a stability figure over a different sample is a figure about a different
question.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from novel_popularity.config import output_dir
from novel_popularity.features.contour import bin_stability
from novel_popularity.pipeline import surprisal_dir
from novel_popularity.surprisal import ScoredDocument

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

FLOOR = 100
BIN_COUNTS = (80, 90, 100, 110, 120)
REPORTED = ("contour_slope", "contour_slope_early", "contour_std")


def main() -> None:
    features = pd.read_parquet(output_dir() / "pilot_features.parquet")
    eligible = features[features["ratings_count"] >= FLOOR]

    series = []
    for gutenberg_id in eligible["gutenberg_id"]:
        path = surprisal_dir() / f"{int(gutenberg_id)}.npz"
        if path.exists():
            series.append(ScoredDocument.load(path).scored.astype(np.float64))
    logger.info("%d books above %d ratings", len(series), FLOOR)

    stability = bin_stability(series, BIN_COUNTS)
    table = pd.DataFrame(stability).T.sort_index()
    table.columns = [f"rho(100, {c})" for c in table.columns]
    table["worst"] = table.min(axis=1)
    print(table.round(3).to_string())

    print("\nfeatures the result now rests on:")
    for name in REPORTED:
        worst = float(table.loc[name, "worst"])
        verdict = "grid-dependent" if worst <= 0.7 else "stable"
        print(f"  {name}: worst rho = {worst:.3f}  -> {verdict}")


if __name__ == "__main__":
    main()
