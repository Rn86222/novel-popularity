"""Run the designated primary family against the rating, with shrinkage.

Two omissions this fixes, both of which the earlier conclusion rests on.

The primary family — the five features held apart with a Bonferroni correction
inside their own set — has only ever been tested against ``ratings_count``. It
was declared unsupported on that basis. Against ``average_rating`` two of its
members hold at every rating floor from zero to five hundred, and nobody had run
the family there.

And the rating has been handled by a floor: analyse books above a hundred
ratings, discard the rest. Shrinkage keeps every book and weighs it by how much
is behind it, which removes the floor as a choice and, because noise in an
outcome attenuates R2, recovers effect size the floor was leaving on the table.

Both outcomes are reported. If shrinkage matters, the two columns differ; if it
does not, that is worth knowing before the sweep over floors is trusted.
"""

from __future__ import annotations

import logging

import pandas as pd

from novel_popularity.analysis import DEFAULT_CONTROLS, test_primary_hypothesis, within_group_effect
from novel_popularity.config import output_dir
from novel_popularity.goodreads.genres import attach_genre_shares
from novel_popularity.prediction import compare_feature_sets
from novel_popularity.shrinkage import reliability, shrink, variance_components

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

MEAN_AND_SPREAD = ("mean", "std", "coefficient_of_variation")


def main() -> None:
    frame = pd.read_parquet(output_dir() / "pilot_features.parquet")

    # The feature table predates the rename of cwt_nonstationarity, so the
    # primary family would run with four of its five members and divide the
    # Bonferroni correction by the wrong number. Same quantity, older name.
    if "cwt_mix_dispersion_excess" not in frame.columns:
        frame["cwt_mix_dispersion_excess"] = frame["cwt_nonstationarity_excess"]
        logger.info("aliased cwt_nonstationarity_excess to its current name")

    components = variance_components(
        frame["average_rating"].to_numpy(), frame["ratings_count"].to_numpy()
    )
    frame["rating_shrunk"] = shrink(
        frame["average_rating"].to_numpy(), frame["ratings_count"].to_numpy(), components
    )
    frame["rating_reliability"] = reliability(frame["ratings_count"].to_numpy(), components)
    frame, genres = attach_genre_shares(frame)

    print("=== variance components ===")
    print(f"within-book variance   {components.within:.4f}")
    print(f"between-book variance  {components.between:.4f}")
    print(f"pseudo-count m         {components.pseudo_count:.1f} ratings")
    print(f"population mean        {components.population_mean:.4f}")
    print("\nreliability n/(n+m) across the corpus:")
    print(frame["rating_reliability"].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).round(3))
    print("\nhow far shrinkage moves the rating:")
    moved = (frame["rating_shrunk"] - frame["average_rating"]).abs()
    print(moved.describe(percentiles=[0.5, 0.9, 0.99]).round(4).to_string())

    for outcome in ("average_rating", "rating_shrunk"):
        print(f"\n=== primary family against {outcome}, whole corpus ===")
        print(test_primary_hypothesis(frame, outcome).to_string(index=False))

        print(f"\n{outcome}: primary family within authors, genre controlled")
        rows = []
        for feature in test_primary_hypothesis(frame, outcome)["feature"]:
            inside = within_group_effect(frame, feature, outcome, (*DEFAULT_CONTROLS, *genres))
            rows.append(
                {
                    "feature": feature,
                    "coefficient": round(inside["coefficient"], 4),
                    "p": f"{inside['p']:.2e}",
                }
            )
        print(pd.DataFrame(rows).to_string(index=False))

    print("\n=== held-out prediction of the shrunk rating ===")
    temporal = [c for c in frame.columns if c.endswith("_excess")]
    multiscale = [c for c in temporal if c.startswith(("dfa_", "wavelet_", "cwt_"))]
    sets = {
        "metadata+genre": [*DEFAULT_CONTROLS, *genres],
        "metadata+genre+multiscale": [*DEFAULT_CONTROLS, *genres, *multiscale],
        "metadata+genre+mean_and_spread": [*DEFAULT_CONTROLS, *genres, *MEAN_AND_SPREAD],
        "metadata+genre+all temporal": [*DEFAULT_CONTROLS, *genres, *temporal],
    }
    logger.info(
        "%d multiscale features, %d order-dependent in total", len(multiscale), len(temporal)
    )
    for outcome in ("average_rating", "rating_shrunk"):
        print(f"\n{outcome}")
        print(
            compare_feature_sets(frame, sets, outcome=outcome, baseline="metadata+genre").to_string(
                index=False
            )
        )


if __name__ == "__main__":
    main()
