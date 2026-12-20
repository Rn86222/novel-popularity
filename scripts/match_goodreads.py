"""Match every selected Gutenberg novel to a Goodreads work; see docs/measurement-log.md.

Writes one row per selected book, matched or not, to outputs/goodreads/<run>/matches.parquet.

rye run python scripts/match_goodreads.py --min-words <n> [--max-words <n>]
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path

import pandas as pd

from novel_popularity.config import ensure_dir, resolve_run, today
from novel_popularity.corpus import GutenbergCorpus, novel_catalogue
from novel_popularity.popularity.goodreads import (
    MATCHING_VERSION,
    build_and_cache,
    match_to_works,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-words", type=int, required=True)
    parser.add_argument("--max-words", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="rewrite an existing result")
    parser.add_argument("--date", default=today())
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    corpus = GutenbergCorpus(min_words=args.min_words, max_words=args.max_words)
    works_path = build_and_cache()
    run = resolve_run(
        "goodreads",
        {
            "corpus": corpus.label,
            "matching": MATCHING_VERSION,
            "goodreads_works_sha256": sha256(works_path),
        },
        (corpus.label, MATCHING_VERSION),
        date=args.date,
    )
    target = run.directory / "matches.parquet"
    if target.exists() and not args.force:
        print(f"{target} exists; pass --force to rewrite it")
        return 0

    books = novel_catalogue(min_words=args.min_words, max_words=args.max_words)
    matches = match_to_works(books, pd.read_parquet(works_path))
    matches.to_parquet(ensure_dir(run.save().directory) / "matches.parquet", index=False)

    print(f"wrote {target}")
    print(matches["match"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
