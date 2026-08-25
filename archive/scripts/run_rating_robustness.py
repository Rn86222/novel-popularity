"""Is the mean-and-spread effect on average rating something other than genre or author?

Adding the mean and spread of surprisal to the metadata baseline nearly triples
out-of-sample R2
for ``average_rating`` among books with a hundred ratings or more, +0.092 with an
interval well clear of zero. That is by a wide margin the largest effect this
project has measured, and it was found by changing the outcome and imposing a
rating floor rather than by any new feature, so the first duty is to try to
explain it away.

Three attempts, each removing a different rival.

Genre. Reader-shelf genre shares fix the rating norms of a category: romance and
literary fiction are not rated on the same scale, and formulaic genres are both
easier to predict and rated differently. Shares, never counts — a shelf's vote
count rises with readership, so controlling on it would control on popularity.

Author. Centring inside authors removes standing, era and house style at once,
which no list of controls does as completely. If the effect is that some writers
write plainly and are liked, it lives between authors and dies here.

Reach. Widely read books are rated higher in this corpus (rho = +0.292) and
canonical texts are the ones a language model has read most of, so low surprisal
and high rating could both follow from fame without either causing the other.
This is the weakest of the three, because rating count is a crude stand-in for
how often a text appears in pretraining, and only an exposure count would settle
it.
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

FLOOR = 100
OUTCOME = "average_rating"
MEAN_AND_SPREAD = ("mean", "std", "coefficient_of_variation")
"""The mean of the surprisal series, its spread, and their ratio.

Named for what they are. These were called "level" here and "水準" in the
documents, which is not a term for them: level effect already means
something else in econometrics — a shift in a series against a change in its
trend — and a reader has to guess. They are statistics of the distribution of
surprisal values, unchanged by shuffling the book."""


def main() -> None:
    frame = pd.read_parquet(output_dir() / "pilot_features.parquet")
    frame, genre_columns = attach_genre_shares(frame)
    eligible = frame[frame["ratings_count"] >= FLOOR]
    logger.info(
        "%d books at floor %d; %d carry genre shares",
        len(eligible),
        FLOOR,
        int(eligible[genre_columns].notna().all(axis=1).sum()),
    )

    print(f"=== {OUTCOME}, coefficient per SD, books with >= {FLOOR} ratings ===")
    rows = []
    for feature in MEAN_AND_SPREAD:
        plain = partial_effect(eligible, feature, OUTCOME, DEFAULT_CONTROLS)
        with_genre = partial_effect(eligible, feature, OUTCOME, (*DEFAULT_CONTROLS, *genre_columns))
        with_reach = partial_effect(
            eligible, feature, OUTCOME, (*DEFAULT_CONTROLS, "log_ratings_count")
        )
        everything = partial_effect(
            eligible, feature, OUTCOME, (*DEFAULT_CONTROLS, *genre_columns, "log_ratings_count")
        )
        inside_authors = within_group_effect(
            eligible, feature, OUTCOME, (*DEFAULT_CONTROLS, *genre_columns)
        )
        rows.append(
            {
                "feature": feature,
                "base": f"{plain['coefficient']:+.4f} ({plain['p']:.1e})",
                "+genre": f"{with_genre['coefficient']:+.4f} ({with_genre['p']:.1e})",
                "+reach": f"{with_reach['coefficient']:+.4f} ({with_reach['p']:.1e})",
                "+both": f"{everything['coefficient']:+.4f} ({everything['p']:.1e})",
                "within author +genre": (
                    f"{inside_authors['coefficient']:+.4f} ({inside_authors['p']:.1e})"
                    if "coefficient" in inside_authors
                    else "n/a"
                ),
                "n_within": int(inside_authors.get("n", 0)),
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))

    print(f"\n=== held-out prediction of {OUTCOME}, floor {FLOOR} ===")
    sets = {
        "metadata": list(DEFAULT_CONTROLS),
        "metadata+genre": [*DEFAULT_CONTROLS, *genre_columns],
        "metadata+mean_and_spread": [*DEFAULT_CONTROLS, *MEAN_AND_SPREAD],
        "metadata+genre+mean_and_spread": [*DEFAULT_CONTROLS, *genre_columns, *MEAN_AND_SPREAD],
    }
    for within in (False, True):
        print(f"\n{'within author' if within else 'between books'}")
        print(
            compare_feature_sets(
                eligible, sets, outcome=OUTCOME, baseline="metadata+genre", within_group=within
            ).to_string(index=False)
        )


if __name__ == "__main__":
    main()
