"""The 2022 annual access ranking of 青空文庫, one row per ranked work.

Only the top 500 works per format (text, XHTML) have an access figure; the rest
are missing, not zero.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Final

import pandas as pd

from novel_popularity.config import data_dir
from novel_popularity.corpus.aozora import AUTHOR_ROLE, CATALOGUE_NAME, ID_COLUMN, ROLE_COLUMN

logger = logging.getLogger(__name__)

ACCESS_COLUMN: Final = "アクセス数"
PERSON_COLUMN: Final = "人物ID"
FIRST_PUBLISHED_COLUMN: Final = "初出"
RELEASED_COLUMN: Final = "公開日"

_YEAR: Final = re.compile(r"(1[5-9]\d{2}|20\d{2})")


def first_published_year(value: object) -> float:
    """The Gregorian year in a 初出 field, as in ``「中央公論」1920（大正9）年4月``."""
    if not isinstance(value, str):
        return float("nan")
    match = _YEAR.search(value)
    return float(match.group(1)) if match else float("nan")


def load_ranking(path: Path | None = None) -> pd.DataFrame:
    """Ranked works with ``text_id``, ``access_count``, ``author_id`` and two years.

    The access figure sits on one contributor's row, not necessarily the author's;
    ``author_id`` is taken from the author's row, or from that contributor if none.
    """
    source = path or data_dir() / "aozora" / CATALOGUE_NAME
    frame = pd.read_csv(source, encoding="utf-8-sig", low_memory=False)
    authors = frame[frame[ROLE_COLUMN] == AUTHOR_ROLE].drop_duplicates(ID_COLUMN)
    author_of = dict(zip(authors[ID_COLUMN], authors[PERSON_COLUMN], strict=True))

    ranked = frame[frame[ACCESS_COLUMN].notna()].drop_duplicates(ID_COLUMN)
    author_ids = ranked[ID_COLUMN].map(author_of)
    if missing := int(author_ids.isna().sum()):
        logger.warning("%d ranked works have no author row; using the contributor", missing)
    return pd.DataFrame(
        {
            "text_id": ranked[ID_COLUMN].astype(int).to_numpy(),
            "access_count": ranked[ACCESS_COLUMN].astype(float).to_numpy(),
            "author_id": author_ids.fillna(ranked[PERSON_COLUMN]).astype(int).to_numpy(),
            "first_published_year": ranked[FIRST_PUBLISHED_COLUMN]
            .map(first_published_year)
            .to_numpy(),
            "released_year": pd.to_datetime(
                ranked[RELEASED_COLUMN], errors="coerce"
            ).dt.year.to_numpy(),
        }
    )
