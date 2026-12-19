"""List the surprisal computed so far: each run's settings and how many books it holds.

rye run python scripts/list_scores.py [--text-id <id>]
"""

from __future__ import annotations

import argparse

import pandas as pd

from novel_popularity.pipeline import scored_books


def shown(value: object) -> object:
    missing = value is None or value is pd.NA or value != value  # NaN is not equal to itself
    return "not recorded" if missing else value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text-id", type=int, help="list only the runs that hold this book")
    args = parser.parse_args()

    books = scored_books()
    if args.text_id is not None:
        books = books[books["text_id"] == args.text_id]
    if books.empty:
        print("no surprisal found")
        return 0
    for run, group in books.groupby("run", sort=True):
        first = group.iloc[0]
        print(run)
        print(f"  model     {first['model_id']} @ {str(first['model_revision'])[:7]}")
        print(
            f"  window    {first['window_size']}, context {first['context_prefix']}, "
            f"{first['dtype']}, batch {shown(first['batch_size'])}"
        )
        print(f"  corpus    {shown(first['corpus'])}")
        print(f"  prose     {first['preprocessing']}")
        print(f"  books     {len(group)} ({int(group['has_units'].sum())} with unit tables)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
