"""Copy the HTML of every candidate Gutenberg novel from the rsync mirror; see docs/pipeline.md.

Selection reads the body of every candidate, so all of them are fetched before any draw.
"""

from __future__ import annotations

import argparse
import logging

from novel_popularity.corpus import candidate_novels, fetch_html


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    books = candidate_novels()
    missing = fetch_html([int(str(value)) for value in books["text_id"]])
    print(f"{len(books) - len(missing)} of {len(books)} books have their HTML on disk")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
