"""Fetch the UCSD Goodreads Book Graph dumps.

Files come from the lab's plain-HTTP mirror rather than the Google Drive links
on the project page: Drive serves large files behind a confirmation interstitial
and throttles repeated access, while the mirror supports ranged resumption.

Citation required by the dataset authors:
    Mengting Wan, Julian McAuley. "Item Recommendation on Monotonic Behavior
    Chains", RecSys 2018.
    Mengting Wan, Rishabh Misra, Ndapa Nakashole, Julian McAuley. "Fine-Grained
    Spoiler Detection from Large-Scale Review Corpora", ACL 2019.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import requests
from tqdm import tqdm

from novel_popularity.config import data_dir, ensure_dir

logger = logging.getLogger(__name__)

BASE_URL = "https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/"

REQUIRED_DUMPS: tuple[str, ...] = (
    "goodreads_books.json.gz",
    "goodreads_book_authors.json.gz",
    "goodreads_book_genres_initial.json.gz",
    "goodreads_book_works.json.gz",
)
"""What the work-level table is built from, and all the pipeline reads.

About 2.1 GB together. The book-level dump carries the average rating and how
many ratings stand behind it, which the reported outcomes are computed from;
works collapses editions to one row, authors supplies each author's total
ratings, genres the shelf shares.
"""

READER_DUMPS: tuple[str, ...] = (
    "book_id_map.csv",
    "goodreads_reviews_dedup.json.gz",
    "goodreads_interactions.csv",
    "user_id_map.csv",
)
"""Individual ratings and review text: about 9.3 GB, read by nothing here.

They were fetched to measure the spread of ratings *within* a book, which the
book-level average discards and which is several times the spread of book
means. That figure is now estimated by moments from the book-level dump
instead (:mod:`novel_popularity.shrinkage`), so these are off the reproduction
path. They stay listed because a reader-level analysis needs them, and because
the exploratory work recorded in docs/FINDINGS.md used them.
"""

DUMPS: tuple[str, ...] = REQUIRED_DUMPS + READER_DUMPS

_CHUNK_SIZE = 1 << 20
_MAX_ATTEMPTS = 5
_TIMEOUT = (10.0, 60.0)


def goodreads_dir() -> Path:
    return data_dir() / "goodreads"


def download(name: str, *, force: bool = False) -> Path:
    """Download one dump, resuming a partial transfer where the server allows it.

    The download lands in a ``.part`` file and is renamed only once the server's
    advertised length is fully received, so an interrupted run can never leave
    behind a truncated file that later looks complete.
    """
    if name not in DUMPS:
        raise KeyError(f"unknown dump {name!r}; known: {sorted(DUMPS)}")

    destination = ensure_dir(goodreads_dir()) / name
    if destination.exists() and not force:
        logger.info("%s already present (%.2f GB)", name, destination.stat().st_size / 1024**3)
        return destination

    partial = destination.with_suffix(destination.suffix + ".part")
    if force and partial.exists():
        partial.unlink()

    url = BASE_URL + name
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        try:
            _fetch(url, partial)
        except (requests.RequestException, OSError) as exc:
            if attempt == _MAX_ATTEMPTS:
                raise RuntimeError(f"giving up on {name} after {attempt} attempts") from exc
            backoff = 2.0**attempt
            logger.warning("%s: %s (attempt %d, retrying in %.0fs)", name, exc, attempt, backoff)
            time.sleep(backoff)
        else:
            partial.rename(destination)
            return destination

    raise AssertionError("unreachable")


def _fetch(url: str, partial: Path) -> None:
    """Stream ``url`` into ``partial``, continuing from whatever is already there."""
    have = partial.stat().st_size if partial.exists() else 0
    headers = {"Range": f"bytes={have}-"} if have else {}

    with requests.get(url, headers=headers, stream=True, timeout=_TIMEOUT) as response:
        if have and response.status_code == requests.codes.ok:
            # Server ignored the range request; start over rather than append.
            have = 0
        elif response.status_code not in (requests.codes.ok, requests.codes.partial):
            response.raise_for_status()

        remaining = int(response.headers.get("Content-Length", 0))
        mode = "ab" if have else "wb"
        with (
            partial.open(mode) as f,
            tqdm(
                total=remaining + have,
                initial=have,
                unit="B",
                unit_scale=True,
                desc=partial.stem,
            ) as progress,
        ):
            for chunk in response.iter_content(chunk_size=_CHUNK_SIZE):
                f.write(chunk)
                progress.update(len(chunk))

    written = partial.stat().st_size
    expected = have + remaining
    if remaining and written != expected:
        raise OSError(f"incomplete transfer: {written} of {expected} bytes")


def download_all(
    names: tuple[str, ...] = REQUIRED_DUMPS, *, force: bool = False
) -> dict[str, Path]:
    """Fetch several dumps in sequence, skipping any already present.

    Defaults to what the pipeline reads rather than to everything: the
    reader-level dumps are four times the size and no code here opens them.
    """
    return {name: download(name, force=force) for name in names}
