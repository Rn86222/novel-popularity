"""Fetch the Goodreads Book Graph dumps the pipeline reads.

    rye run python scripts/fetch_goodreads.py

Nothing else in this repository does this, and the first stage of
``run_pilot.py`` fails without it: ``build_and_cache`` parses the dumps from
``data/goodreads/`` and does not fetch them. This is the step that was missing
from the reproduction path.

Transfers resume, so an interrupted run can be repeated.

Fetches ``REQUIRED_DUMPS`` by default and adds ``READER_DUMPS`` under
``--reader-dumps``; which is which, and why, is on those two constants.

Parsing 2.3M JSON records into the work-level table takes several minutes and
happens once; ``--build`` does it here rather than leaving it to the first
scoring run.
"""

from __future__ import annotations

import argparse
import logging

from novel_popularity.goodreads import (
    READER_DUMPS,
    REQUIRED_DUMPS,
    build_and_cache,
    download_all,
    goodreads_dir,
)

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reader-dumps",
        action="store_true",
        help="also fetch the individual ratings and review text (about 9.3 GB); "
        "no code in this repository reads them",
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="also build the work-level table, which the first scoring run would "
        "otherwise spend several minutes on",
    )
    parser.add_argument(
        "--force", action="store_true", help="re-download even where the file is present"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    names = REQUIRED_DUMPS + READER_DUMPS if args.reader_dumps else REQUIRED_DUMPS
    print(f"fetching {len(names)} dumps into {goodreads_dir()}")
    fetched = download_all(names, force=args.force)
    total = sum(path.stat().st_size for path in fetched.values())
    print(f"\n{len(fetched)} dumps present, {total / 1024**3:.1f} GB")

    if args.build:
        print("\nbuilding the work-level table")
        print(f"wrote {build_and_cache(force=args.force)}")
    else:
        print("\nrun with --build to parse them now; otherwise the first scoring run will")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
