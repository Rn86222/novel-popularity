"""Does surprisal predict completion, once reach is divided out?

The negative result so far is about ``ratings_count``, which is mostly a count
of who encountered a book — a quantity its prose cannot act on. Completion is a
ratio over people who already started, so reach cancels, and what is left is
closer to the thing the hypothesis is actually about: whether the shape of a
book's information content keeps readers going.

Reach is controlled for anyway. A famous book accumulates ``to-read`` from
people who never start it, which pushes its completion rate down for reasons
that have nothing to do with the book.
"""

from __future__ import annotations

import logging

import pandas as pd

from novel_popularity.analysis import DEFAULT_CONTROLS, partial_effects
from novel_popularity.config import ensure_dir, output_dir
from novel_popularity.goodreads.shelves import build_shelf_table, completion_measures

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

CONTROLS: tuple[str, ...] = (*DEFAULT_CONTROLS, "log_ratings_count")
"""Length, era and author standing as before, plus reach itself."""


def shelf_table() -> pd.DataFrame:
    """Shelf counts per work, cached: the source dump takes minutes to scan."""
    cache = ensure_dir(output_dir()) / "work_shelves.parquet"
    if cache.exists():
        logger.info("using cached %s", cache)
        return pd.read_parquet(cache)
    works = build_shelf_table()
    works.to_parquet(cache, index=False)
    return works


def main() -> None:
    features = pd.read_parquet(output_dir() / "pilot_features.parquet")
    shelves = shelf_table()

    features["work_id"] = features["work_id"].astype(str)
    shelves["work_id"] = shelves["work_id"].astype(str)
    merged = features.merge(shelves, on="work_id", how="left", validate="many_to_one")
    merged = completion_measures(merged)

    logger.info(
        "%d of %d books matched a shelf row",
        int(merged["to_read"].notna().sum()),
        len(merged),
    )
    print(
        merged[["ratings_count", "currently_reading", "to_read", "stall_rate", "conversion"]]
        .describe()
        .to_string()
    )

    for outcome in ("stall_rate", "conversion"):
        print(f"\n=== {outcome}: surprisal features, controlled ===")
        results = partial_effects(merged, outcome, CONTROLS)
        if results.empty:
            print("no feature could be fitted; outcome is degenerate")
            continue
        print(results.head(12).to_string(index=False))
        survivors = results[results["q"] < 0.05]
        print(f"{len(survivors)} of {len(results)} features at q < 0.05")

    merged.to_parquet(output_dir() / "pilot_features_with_completion.parquet", index=False)


if __name__ == "__main__":
    main()
