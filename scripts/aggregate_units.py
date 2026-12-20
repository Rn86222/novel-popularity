"""Sum token surprisal over sentences, paragraphs and chapters; see docs/pipeline.md.

rye run python scripts/aggregate_units.py outputs/scores/<run>
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from novel_popularity import pipeline


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path, help="a directory under outputs/scores/")
    parser.add_argument("--force", action="store_true", help="rewrite existing tables")
    parser.add_argument("--shard", type=int, default=0, help="index of this shard")
    parser.add_argument("--n-shards", type=int, default=1)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    written = pipeline.aggregate_units(
        args.scores, force=args.force, shard=args.shard, n_shards=args.n_shards
    )
    print(f"wrote {written} tables into {pipeline.units_dir(args.scores)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
