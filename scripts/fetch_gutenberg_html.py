"""Copy the HTML of the drawn Gutenberg books from the rsync mirror; see docs/PIPELINE.md.

rye run python scripts/fetch_gutenberg_html.py --n-books 200
"""

from __future__ import annotations

import argparse
import logging

from novel_popularity import pipeline
from novel_popularity.config import today
from novel_popularity.corpus import GutenbergCorpus, fetch_html


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-books", type=int, default=200)
    parser.add_argument("--date", default=today(), help="as for compute_surprisal.py")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    corpus = pipeline.build_corpus(GutenbergCorpus(), args.n_books, date=args.date)
    missing = fetch_html([int(str(value)) for value in corpus["text_id"]])
    print(f"{len(corpus) - len(missing)} of {len(corpus)} books have their HTML on disk")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
