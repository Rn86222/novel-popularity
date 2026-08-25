"""Does surprisal say anything a 1948 readability index does not?

The mean surprisal of a book is the largest effect here: books the model finds
predictable
are rated higher, and it survives genre, reach and author. "Predictable" reads
naturally as "easy", and if that is all it means, then Flesch already published
this and the contribution is nil.

The test gives readability the first chance. Classical statistics — sentence
length, syllables per word, Flesch, long-word rate, windowed type-token ratio,
hapax rate, dialogue rate — go into the baseline, and surprisal is asked to add
something after them.

Both directions are informative. If surprisal adds nothing, this project's one
robust result is a rediscovery, and that is worth knowing before more is built
on it. If it adds something, the next question is what a language model sees
that word and sentence counts do not.

Features are computed on the same prose that was scored, produced by the same
``to_prose`` call, so the two blocks describe the same text.
"""

from __future__ import annotations

import logging

import pandas as pd

from novel_popularity.analysis import DEFAULT_CONTROLS, partial_effect
from novel_popularity.config import ensure_dir, output_dir
from novel_popularity.corpus import load_texts, to_prose
from novel_popularity.features.readability import readability_features, readability_names
from novel_popularity.goodreads.genres import attach_genre_shares
from novel_popularity.prediction import compare_feature_sets

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

FLOOR = 100
MEAN_AND_SPREAD = ("mean", "std", "coefficient_of_variation")
"""The mean of the surprisal series, its spread, and their ratio.

Named for what they are. These were called "level" here and "水準" in the
documents, which is not a term for them: level effect already means
something else in econometrics — a shift in a series against a change in its
trend — and a reader has to guess. They are statistics of the distribution of
surprisal values, unchanged by shuffling the book."""


def build(features: pd.DataFrame) -> pd.DataFrame:
    cache = ensure_dir(output_dir()) / "readability.parquet"
    if cache.exists():
        logger.info("using cached %s", cache)
        return pd.read_parquet(cache)

    ids = [int(i) for i in features["gutenberg_id"]]
    texts = load_texts(ids)
    logger.info("loaded %d of %d texts", len(texts), len(ids))

    rows = []
    for gutenberg_id in ids:
        raw = texts.get(gutenberg_id)
        if raw is None:
            continue
        rows.append(
            {
                "gutenberg_id": gutenberg_id,
                **readability_features(to_prose(raw)),
            }
        )
    table = pd.DataFrame(rows)
    table.to_parquet(cache, index=False)
    logger.info("built readability for %d books", len(table))
    return table


def main() -> None:
    features = pd.read_parquet(output_dir() / "pilot_features.parquet")
    frame = features.merge(build(features), on="gutenberg_id", how="inner")
    frame, genre_columns = attach_genre_shares(frame)
    names = [n for n in readability_names() if n in frame.columns]

    eligible = frame[frame["ratings_count"] >= FLOOR]
    logger.info("%d books at floor %d", len(eligible), FLOOR)

    print("=== how much do the two blocks overlap? (Spearman) ===")
    overlap = (
        eligible[[*MEAN_AND_SPREAD, *names]]
        .corr(method="spearman")
        .loc[list(MEAN_AND_SPREAD), names]
    )
    print(overlap.round(3).to_string())

    for outcome in ("average_rating", "log_ratings_count"):
        print(f"\n=== {outcome}: mean and spread of surprisal after readability ===")
        rows = []
        for feature in MEAN_AND_SPREAD:
            plain = partial_effect(eligible, feature, outcome, DEFAULT_CONTROLS)
            after = partial_effect(eligible, feature, outcome, (*DEFAULT_CONTROLS, *names))
            after_all = partial_effect(
                eligible, feature, outcome, (*DEFAULT_CONTROLS, *names, *genre_columns)
            )
            rows.append(
                {
                    "feature": feature,
                    "base": f"{plain['coefficient']:+.4f} ({plain['p']:.1e})",
                    "+readability": f"{after['coefficient']:+.4f} ({after['p']:.1e})",
                    "+readability+genre": f"{after_all['coefficient']:+.4f} ({after_all['p']:.1e})",
                }
            )
        print(pd.DataFrame(rows).to_string(index=False))

        print(f"\nheld-out prediction of {outcome}, floor {FLOOR}")
        sets = {
            "metadata": list(DEFAULT_CONTROLS),
            "metadata+readability": [*DEFAULT_CONTROLS, *names],
            "metadata+mean_and_spread": [*DEFAULT_CONTROLS, *MEAN_AND_SPREAD],
            "metadata+readability+mean_and_spread": [*DEFAULT_CONTROLS, *names, *MEAN_AND_SPREAD],
            "metadata+readability+genre": [*DEFAULT_CONTROLS, *names, *genre_columns],
            "everything": [*DEFAULT_CONTROLS, *names, *genre_columns, *MEAN_AND_SPREAD],
        }
        print(
            compare_feature_sets(
                eligible, sets, outcome=outcome, baseline="metadata+readability"
            ).to_string(index=False)
        )


if __name__ == "__main__":
    main()
