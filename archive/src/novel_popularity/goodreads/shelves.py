"""Reading-state shelf counts, as a measure of popularity that divides out reach.

``ratings_count`` is dominated by how many people encountered a book at all,
which no property of its prose can influence. The shelves Goodreads users move
a book through are counted per book in the same dump, and a *ratio* between a
shelf and the rating count conditions on the encounter, leaving the part a text
could plausibly act on: whether people who started it went on to finish.

Two properties of the dump shape everything here, and both were found by
measurement rather than assumption.

**There is no ``read`` shelf.** Goodreads' third reading state does not appear
in ``popular_shelves`` at all — in a 3,000-record sample, zero records carry it,
against 2,869 carrying ``to-read``. A completion rate cannot be formed
directly; ``ratings_count`` stands in for finishers, since rating a novel
implies having got through it.

**Shelf counts are already per work.** Every edition of a work repeats the same
``to-read`` and ``currently-reading`` figures — 78 editions of one work all read
742,446 — whereas ``ratings_count`` genuinely differs per edition. Summing
shelves over editions therefore multiplies them by the edition count, which is
itself a function of popularity. They are taken with ``max``, not summed, and
this is the opposite of what :mod:`.books` must do with ratings.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from novel_popularity.goodreads.books import _to_int, iter_json_lines
from novel_popularity.goodreads.download import goodreads_dir

logger = logging.getLogger(__name__)

READING_SHELVES: tuple[str, ...] = ("to-read", "currently-reading")
"""The reading-state shelves that the dump actually carries.

Every other shelf name is user-invented and means whatever its owner decided, so
no other shelf supports a comparison across books.
"""

MIN_FINISHED = 10
"""Below this many finishers a ratio is mostly counting noise: at five it can
take six values and moves by 20 points per person."""


def _shelf_counts(record: dict[str, Any]) -> dict[str, int]:
    """Counts for the reading-state shelves of one edition, zero-filled.

    ``popular_shelves`` holds only a book's most-used shelves, so a state that
    never made that list is absent rather than zero. Reading it as zero is right
    for these two: they are shelves Goodreads maintains by default, so a book
    whose ``to-read`` did not make its own top list has a negligible count.
    """
    counts = dict.fromkeys(READING_SHELVES, 0)
    for shelf in record.get("popular_shelves") or []:
        name = shelf.get("name")
        if name in counts:
            counts[name] = _to_int(shelf.get("count")) or 0
    return counts


def build_shelf_table(*, path: Path | None = None) -> pd.DataFrame:
    """One row per work, with reading-state shelf counts.

    Editions are collapsed with ``max`` rather than ``sum``: the counts are
    already work-level and repeated on every edition row (see the module
    docstring), so summing would multiply them by the number of editions.
    """
    source = path or goodreads_dir() / "goodreads_books.json.gz"
    rows: list[dict[str, Any]] = []

    for record in iter_json_lines(source, description="shelves"):
        work_id = record.get("work_id")
        if not work_id:
            continue
        rows.append({"work_id": work_id, **_shelf_counts(record)})

    editions = pd.DataFrame(rows)
    logger.info("read shelves for %d editions", len(editions))

    works = editions.groupby("work_id", sort=False)[list(READING_SHELVES)].max().reset_index()
    works = works.rename(columns={"to-read": "to_read", "currently-reading": "currently_reading"})
    logger.info("aggregated to %d works", len(works))
    return works


def completion_measures(frame: pd.DataFrame, *, min_finished: int = MIN_FINISHED) -> pd.DataFrame:
    """Add retention ratios to a table carrying shelf counts and ``ratings_count``.

    ``stall_rate`` is readers currently in the middle of the book against those
    who finished and rated it. It is the closest thing this dump supports to
    abandonment, and it is the one the reading-continuation account of interest
    speaks to.

    ``conversion`` is finishers against everyone who ever wanted the book. It
    mixes retention with intention: a famous book collects ``to-read`` from
    people who never start it, so this falls as fame rises for reasons that have
    nothing to do with the prose. Reported because the two disagreeing says
    which of those forces is operating.

    Both are left missing below ``min_finished`` rather than computed and
    down-weighted later, because a rate over three readers entering a regression
    as though it were a rate over three thousand is how count noise becomes a
    coefficient.

    A caveat that no control repairs: ``currently-reading`` is a snapshot at the
    dump date while ``ratings_count`` accumulated over the site's whole history,
    so the ratio is a flow over a stock. For books a century out of copyright
    that is near enough to a steady state to interpret, but it is not a rate
    over the same population.
    """
    for column in ("to_read", "currently_reading", "ratings_count"):
        if column not in frame.columns:
            raise KeyError(f"completion_measures needs {column!r}")

    result = frame.copy()
    finished = result["ratings_count"].astype(float)
    enough = finished >= min_finished

    result["stall_rate"] = (
        result["currently_reading"] / (result["currently_reading"] + finished)
    ).where(enough)
    result["conversion"] = (finished / (finished + result["to_read"])).where(enough)
    logger.info(
        "%d of %d works have at least %d finishers",
        int(enough.sum()),
        len(result),
        min_finished,
    )
    return result
