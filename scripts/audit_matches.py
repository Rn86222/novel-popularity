"""Draw matched books to read, and mark matches whose author or year look inconsistent.

Writes, under outputs/measurements/goodreads_match_audit/<matches run>/, a random sample of
matched books (sample_seed<seed>.csv) and every matched book with the two marks (marks.csv).
The marks only point at books to read; they do not decide a match.

rye run python scripts/audit_matches.py outputs/goodreads/<run> --n <n> --seed <seed>
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from novel_popularity.config import ensure_dir, output_dir
from novel_popularity.popularity.goodreads import MATCHED
from novel_popularity.popularity.goodreads.matching import _fold

_LIFESPAN = re.compile(r"(\d{3,4})?\??\s*-\s*(\d{3,4})?\??\s*$")
_WORDS = re.compile(r"[a-z]+")

COLUMNS = [
    "text_id",
    "title",
    "author",
    "n_words",
    "title_gr",
    "matched_author",
    "original_title",
    "original_publication_year",
    "num_pages",
    "ratings_count",
    "average_rating",
    "n_works_with_key",
    "forename_differs",
    "year_outside_life",
]


def lifespan(author: object) -> tuple[int | None, int | None]:
    """Birth and death years from a catalogue name such as ``Irving, Washington, 1783-1859``."""
    found = _LIFESPAN.search(author) if isinstance(author, str) else None
    if not found:
        return None, None
    born, died = found.groups()
    return (int(born) if born else None), (int(died) if died else None)


def forename_initial(name: object, *, surname_first: bool) -> str:
    if not isinstance(name, str):
        return ""
    folded = _fold(name).lower()
    part = folded.split(",")[1] if surname_first and "," in folded else folded
    words = _WORDS.findall(part)
    return words[0][0] if words else ""


def marks(matched: pd.DataFrame) -> pd.DataFrame:
    """Mark a differing forename initial, and a year before birth + 10 or after death + 30."""
    marked = matched.copy()
    gutenberg = marked["author"].map(lambda a: forename_initial(a, surname_first=True))
    goodreads = marked["matched_author"].map(lambda a: forename_initial(a, surname_first=False))
    marked["forename_differs"] = (gutenberg != "") & (goodreads != "") & (gutenberg != goodreads)
    spans = marked["author"].map(lifespan)
    year = marked["original_publication_year"]
    born = spans.map(lambda s: s[0]).astype("Float64")
    died = spans.map(lambda s: s[1]).astype("Float64")
    marked["year_outside_life"] = ((year < born + 10) | (year > died + 30)).fillna(False)
    return marked


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matches", type=Path, help="a directory under outputs/goodreads/")
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()

    matches = pd.read_parquet(args.matches / "matches.parquet")
    if "title_gr" not in matches:
        matches["title_gr"] = matches["title_without_series"]
    matched = marks(matches[matches["match"] == MATCHED])
    destination = ensure_dir(
        output_dir() / "measurements" / "goodreads_match_audit" / args.matches.name
    )
    matched[COLUMNS].to_csv(destination / "marks.csv", index=False)
    sample = matched.sample(n=args.n, random_state=args.seed)
    sample[COLUMNS].to_csv(destination / f"sample_seed{args.seed}.csv", index=False)

    print(f"wrote {destination}")
    print(f"{len(matched)} matched books")
    print(f"forename differs: {int(matched['forename_differs'].sum())}")
    print(f"year outside the author's life: {int(matched['year_outside_life'].sum())}")
    print(f"more than one work shares the key: {int((matched['n_works_with_key'] > 1).sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
