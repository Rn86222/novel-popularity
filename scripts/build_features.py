"""Shape features, levels and covariate columns of every measured book (docs/research-plan.md).

Writes outputs/features/<run>/books.parquet (one row per book) and the same features from
each half of the measured sentences to halves.parquet, for the reliability check.

rye run python scripts/build_features.py --measures outputs/sentence_measures/<run> \
    --n-bins <B> --smoothing-width <w> --reversal-threshold <delta> --n-permutations <P> \
    --seed <seed>
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from novel_popularity.analysis import (
    ShapeParams,
    book_features,
    book_rng,
    half_features,
    level_and_spread,
)
from novel_popularity.config import ensure_dir, resolve_run, today

logger = logging.getLogger(__name__)

BOOK_COLUMNS = ["text_id", "author", "genre", "ratings_count", "average_rating"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measures", type=Path, required=True)
    parser.add_argument("--n-bins", type=int, required=True, help="B")
    parser.add_argument("--smoothing-width", type=int, required=True, help="w, odd")
    parser.add_argument("--reversal-threshold", type=float, required=True, help="delta")
    parser.add_argument("--n-permutations", type=int, required=True, help="P")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--date", default=today())
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    params = ShapeParams(
        n_bins=args.n_bins,
        smoothing_width=args.smoothing_width,
        reversal_threshold=args.reversal_threshold,
        n_permutations=args.n_permutations,
    )
    measured = json.loads((args.measures / "manifest.json").read_text(encoding="utf-8"))
    books = pd.read_parquet(measured["settings"]["matches"], columns=BOOK_COLUMNS)
    books = books.set_index("text_id")

    rows: list[dict[str, object]] = []
    first_halves: list[dict[str, object]] = []
    second_halves: list[dict[str, object]] = []
    for path in tqdm(sorted(args.measures.glob("*.parquet")), desc="features", unit="book"):
        text_id = int(path.stem)
        sentences = pd.read_parquet(path).sort_values("sentence")
        rows.append(
            {
                "text_id": text_id,
                **{str(k): v for k, v in books.loc[text_id].to_dict().items()},
                "n_chars": int(sentences["text_chars"].iloc[0]),
                "n_sentences": len(sentences),
                **level_and_spread(sentences),
                **book_features(sentences, params, book_rng(args.seed, text_id)),
            }
        )
        first, second = half_features(sentences, params, args.seed, text_id)
        first_halves.append({"text_id": text_id, "half": 1, **first})
        second_halves.append({"text_id": text_id, "half": 2, **second})

    run = resolve_run(
        "features",
        {"measures_run": args.measures.name, **vars(params), "seed": args.seed},
        (args.measures.name.split("_", 1)[1], f"B{args.n_bins}-w{args.smoothing_width}"),
        date=args.date,
    ).save()
    destination = ensure_dir(run.directory)
    pd.DataFrame(rows).to_parquet(destination / "books.parquet", index=False)
    pd.DataFrame(first_halves + second_halves).to_parquet(
        destination / "halves.parquet", index=False
    )
    logger.info("wrote features of %d books to %s", len(rows), destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
