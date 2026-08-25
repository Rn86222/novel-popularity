"""Is the contour effect the model remembering famous opening lines?

The two features that survive genre and author centring are the slope of the
contour and the slope over its first third, and the second being the stronger of
the two is what makes this worth checking. Gutenberg is the most reproduced text
there is, and a model that has memorised "It is a truth universally
acknowledged" assigns almost nothing to it — measured at under a nat on this very
corpus. A trough at the opening makes a contour rise, and would do so in exactly
the books whose openings are famous, which are the books that get read.

So the leading fraction of each series is discarded and the features recomputed.
If the effect is the memorised opening it decays as the trim grows. If it holds,
the shape is a property of the whole book.

Only the contour features are recomputed. The multiscale features cost most of
the runtime and none of them is at issue.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from novel_popularity.analysis import DEFAULT_CONTROLS, partial_effect, within_group_effect
from novel_popularity.config import ensure_dir, output_dir
from novel_popularity.features import N_SHUFFLES, SHUFFLE_SEED
from novel_popularity.features.contour import contour_excess
from novel_popularity.goodreads.genres import attach_genre_shares
from novel_popularity.pipeline import surprisal_dir
from novel_popularity.prediction import compare_feature_sets
from novel_popularity.surprisal import ScoredDocument

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

TRIMS = (0.0, 0.01, 0.02, 0.05, 0.10)
FLOOR = 100
OUTCOME = "log_ratings_count"
FEATURES = ("contour_slope_excess", "contour_slope_early_excess", "contour_std_excess")


def build(features: pd.DataFrame) -> pd.DataFrame:
    """Contour excess per book at every trim, cached."""
    cache = ensure_dir(output_dir()) / "leading_trim.parquet"
    if cache.exists():
        logger.info("using cached %s", cache)
        return pd.read_parquet(cache)

    rows = []
    for gutenberg_id in features["gutenberg_id"]:
        path = surprisal_dir() / f"{int(gutenberg_id)}.npz"
        if not path.exists():
            continue
        series = ScoredDocument.load(path).scored.astype(np.float64)
        row: dict[str, object] = {"gutenberg_id": int(gutenberg_id)}
        for trim in TRIMS:
            kept = series[round(trim * series.shape[0]) :]
            excess = contour_excess(kept, n_shuffles=N_SHUFFLES, seed=SHUFFLE_SEED)
            for name in FEATURES:
                row[f"{name}__trim{int(100 * trim):02d}"] = excess[name]
        rows.append(row)

    table = pd.DataFrame(rows)
    table.to_parquet(cache, index=False)
    logger.info("recomputed contours for %d books at %d trims", len(table), len(TRIMS))
    return table


def main() -> None:
    features = pd.read_parquet(output_dir() / "pilot_features.parquet")
    frame = features.merge(build(features), on="gutenberg_id", how="inner")
    frame, genres = attach_genre_shares(frame)
    eligible = frame[frame["ratings_count"] >= FLOOR]
    logger.info("%d books at floor %d", len(eligible), FLOOR)

    for label, controls in (
        ("+genre", (*DEFAULT_CONTROLS, *genres)),
        ("within author +genre", (*DEFAULT_CONTROLS, *genres)),
    ):
        print(f"\n=== {OUTCOME}, {label}, coefficient (p) by leading trim ===")
        rows = []
        for name in FEATURES:
            row: dict[str, str] = {"feature": name}
            for trim in TRIMS:
                column = f"{name}__trim{int(100 * trim):02d}"
                estimate = (
                    within_group_effect(eligible, column, OUTCOME, controls)
                    if label.startswith("within")
                    else partial_effect(eligible, column, OUTCOME, controls)
                )
                row[f"trim {int(100 * trim)}%"] = (
                    f"{estimate['coefficient']:+.3f} ({estimate['p']:.1e})"
                )
            rows.append(row)
        print(pd.DataFrame(rows).to_string(index=False))

    print("\n=== held-out prediction, within author, genre-aware baseline ===")
    print("A coefficient surviving a trim and a held-out gain surviving it are")
    print("different claims, and the second is the one the result rests on.")
    sets = {"metadata+genre": [*DEFAULT_CONTROLS, *genres]}
    for trim in TRIMS:
        sets[f"+contour trimmed {int(100 * trim)}%"] = [
            *DEFAULT_CONTROLS,
            *genres,
            *[f"{name}__trim{int(100 * trim):02d}" for name in FEATURES],
        ]
    print(
        compare_feature_sets(
            eligible, sets, outcome=OUTCOME, baseline="metadata+genre", within_group=True
        ).to_string(index=False)
    )

    print("\n=== does the stored feature agree with the untrimmed recomputation? ===")
    for name in FEATURES:
        stored, redone = eligible[name], eligible[f"{name}__trim00"]
        print(f"{name}: max absolute difference {float((stored - redone).abs().max()):.2e}")


if __name__ == "__main__":
    main()
