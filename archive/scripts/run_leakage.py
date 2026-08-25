"""Is the contour effect reproduction volume rather than information structure?

The effect on readership dies when the first one percent of each book is
trimmed. The mechanism this project has feared is that the opening is where
memorisation lives, so predictor and outcome are joined through how often a text
has been reproduced rather than through anything about the text.

Two probes per book, twenty words each: one at the opening, one at the middle.
The middle is what makes the opening interpretable — a book that is quoted and
excerpted everywhere is reproduced throughout, and the mechanism at issue is
specifically an opening reproduced far more than the book around it.

Three questions follow, in order of how much they decide.

1. Do popular books have more reproduced openings? If not, the mechanism has no
   fuel and the trim result needs another explanation.
2. Does the contour effect survive controlling for it?
3. Is the opening's excess over the middle larger for popular books? That is the
   mechanism in its specific form rather than general fame.

Results are written line by line so an interrupted run resumes rather than
restarts, and the API is called with a delay and exponential backoff.
"""

from __future__ import annotations

import argparse
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from novel_popularity.analysis import DEFAULT_CONTROLS, partial_effect, within_group_effect
from novel_popularity.chapters import prose_and_boundaries
from novel_popularity.config import ensure_dir, output_dir
from novel_popularity.corpus import load_texts
from novel_popularity.goodreads.genres import attach_genre_shares
from novel_popularity.leakage import DEFAULT_INDEX, probe_set, region_counts
from novel_popularity.prediction import compare_feature_sets

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DELAY = 0.15
"""Seconds between calls within a worker. The API is free and public; several
thousand probes arriving as fast as they can be issued is not a reasonable way
to use it."""

N_WORKERS = 4
"""Books queried at once. Serially this run takes fifteen seconds a book and so
five and a half hours, nearly all of it spent waiting on a twenty-word lookup.
Four concurrent connections with the per-call delay kept brings it under an hour
while staying modest against a public research API."""

FLOOR = 100
OUTCOME = "log_ratings_count"
CONTOUR = ("contour_slope_excess", "contour_slope_early_excess", "contour_std_excess")


def cache_path() -> Path:
    return ensure_dir(output_dir()) / "leakage_counts.jsonl"


def collect(features: pd.DataFrame, *, index: str, limit: int | None) -> None:
    """Query every book above the floor that is not already in the cache.

    Ordered by readership so that an interrupted run still covers the books the
    analysis needs, and restricted to the floor because that is where the effect
    under test is estimated — querying the whole corpus would be several times the
    requests for none of the answer.
    """
    path = cache_path()
    done: set[int] = set()
    if path.exists():
        with path.open(encoding="utf-8") as f:
            done = {json.loads(line)["gutenberg_id"] for line in f if line.strip()}
        logger.info("%d books already queried", len(done))

    eligible = features[features["ratings_count"] >= FLOOR].sort_values(
        "ratings_count", ascending=False
    )
    wanted = [int(i) for i in eligible["gutenberg_id"] if int(i) not in done]
    if limit is not None:
        wanted = wanted[:limit]
    if not wanted:
        return

    logger.info("querying %d books with %d workers", len(wanted), N_WORKERS)
    texts = load_texts(wanted)
    lock = threading.Lock()
    written = 0

    def one(gutenberg_id: int) -> dict[str, object] | None:
        raw = texts.get(gutenberg_id)
        if raw is None:
            return None
        prose, offsets = prose_and_boundaries(raw)
        # The first chapter heading is where front matter ends. Without one the
        # probe would land in a preface, so the book is left out rather than
        # measured wrongly.
        start_offset = next((o for o in offsets if o > 0), None)
        if start_offset is None:
            return None
        taken = probe_set(prose, start=start_offset)
        if not taken:
            return None

        row: dict[str, object] = {"gutenberg_id": gutenberg_id, "index": index}
        for region, passages in taken.items():
            counts = region_counts(passages, index=index)
            row[f"{region}_counts"] = counts
            row[f"{region}_n"] = len(counts)
            time.sleep(DELAY)
        return row

    with path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(N_WORKERS) as pool:
        for row in pool.map(one, wanted):
            if row is None:
                continue
            # One writer at a time: a half-written line would break the resume
            # this whole design exists for.
            with lock:
                f.write(json.dumps(row) + "\n")
                f.flush()
            written += 1
            if written % 50 == 0:
                logger.info("%d of %d written", written, len(wanted))


def load_counts() -> pd.DataFrame:
    """One row per book, with each region's probes averaged in log space.

    Averaged rather than summed or maximised: a probe that collided with a
    heading contributes a low value instead of deciding the book, which is the
    whole reason there is more than one.
    """
    rows = [
        json.loads(line)
        for line in cache_path().read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    frame = pd.DataFrame(rows)
    for region in ("opening", "middle"):
        frame[f"log_{region}"] = [
            float(np.mean(np.log1p(counts))) if counts else np.nan
            for counts in frame[f"{region}_counts"]
        ]
    # How much more reproduced the opening is than the rest of the same book.
    frame["opening_excess"] = frame["log_opening"] - frame["log_middle"]
    return frame.drop(columns=["opening_counts", "middle_counts"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", default=DEFAULT_INDEX)
    parser.add_argument("--limit", type=int, default=None, help="query at most this many books")
    parser.add_argument("--no-query", action="store_true", help="analyse the cache as it is")
    args = parser.parse_args()

    features = pd.read_parquet(output_dir() / "pilot_features.parquet")
    if not args.no_query:
        collect(features, index=args.index, limit=args.limit)

    counts = load_counts()
    frame = features.merge(counts, on="gutenberg_id", how="inner")
    frame, genres = attach_genre_shares(frame)
    eligible = frame[frame["ratings_count"] >= FLOOR]
    logger.info("%d books with counts, %d above the floor", len(frame), len(eligible))

    print("=== 1. are popular books more reproduced? ===")
    print(frame[["log_opening", "log_middle", "opening_excess"]].describe().round(3).to_string())
    for column in ("log_opening", "log_middle", "opening_excess"):
        estimate = partial_effect(eligible, column, OUTCOME, DEFAULT_CONTROLS)
        print(f"{column:16s} -> {OUTCOME}: {estimate['coefficient']:+.4f} (p={estimate['p']:.2e})")

    print("\n=== 2. does the contour effect survive controlling for reproduction? ===")
    exposure = ("log_opening", "log_middle")
    rows = []
    for feature in CONTOUR:
        plain = partial_effect(eligible, feature, OUTCOME, (*DEFAULT_CONTROLS, *genres))
        with_exposure = partial_effect(
            eligible, feature, OUTCOME, (*DEFAULT_CONTROLS, *genres, *exposure)
        )
        inside = within_group_effect(
            eligible, feature, OUTCOME, (*DEFAULT_CONTROLS, *genres, *exposure)
        )
        rows.append(
            {
                "feature": feature,
                "+genre": f"{plain['coefficient']:+.4f} ({plain['p']:.1e})",
                "+genre+exposure": (
                    f"{with_exposure['coefficient']:+.4f} ({with_exposure['p']:.1e})"
                ),
                "within author +both": f"{inside['coefficient']:+.4f} ({inside['p']:.1e})",
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n=== held-out, within author, exposure in the baseline ===")
    sets = {
        "metadata+genre+exposure": [*DEFAULT_CONTROLS, *genres, *exposure],
        "+contour": [*DEFAULT_CONTROLS, *genres, *exposure, *CONTOUR],
    }
    print(
        compare_feature_sets(
            eligible,
            sets,
            outcome=OUTCOME,
            baseline="metadata+genre+exposure",
            within_group=True,
        ).to_string(index=False)
    )


if __name__ == "__main__":
    main()
