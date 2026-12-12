"""Which catalogue entries are whole, single prose novels; see docs/PIPELINE.md.

Each rule names why a book is left out, so every exclusion can be counted and checked.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Final

import pandas as pd

SELECTION_VERSION: Final = "v1"
"""Part of the corpus label: bump it whenever a rule below changes which books pass."""

NOT_FICTION: Final = "no fiction subject"
VERSE_OR_DRAMA: Final = "verse or drama"
COLLECTION: Final = "collection of works"
PART: Final = "part of a work"

_FICTION_SUBJECT: Final = re.compile(
    r"\bfiction\b|\bnovels?\b|bildungsroman|"
    r"\b(?:adventure|sea|love|detective and mystery|mystery and detective|western|war|ghost|"
    r"horror|spy|school|humorous|animal|historical|science|domestic|psychological) stories\b",
    re.IGNORECASE,
)
"""A subject heading or subdivision that LoC uses only for fiction."""

_ABOUT_FICTION: Final = re.compile(
    r"\bauthorship\b|\bbiography\b|history and criticism|\bbibliography\b|"
    r"study and teaching|\bdictionaries\b|\bindexes\b",
    re.IGNORECASE,
)
"""Subdivisions that make a fiction heading describe books about fiction."""

_VERSE_OR_DRAMA_SUBJECT: Final = re.compile(
    r"\bpoetry\b|\bpoems\b|\bverse\b|\bballads\b|\bdrama\b|\bplays\b|\btragedies\b|\bcomedies\b",
    re.IGNORECASE,
)
_VERSE_OR_DRAMA_TITLE: Final = re.compile(
    r"\bpoems?\b|\bverses\b|\bballads\b|\ba (?:play|drama|comedy|tragedy)\b", re.IGNORECASE
)

_COLLECTION_SUBJECT: Final = re.compile(
    r"\bshort stories\b|\banthologies\b|\bperiodicals\b|\bfairy tales\b|\bfolklore\b|"
    r"\blegends\b|\bfables\b",
    re.IGNORECASE,
)
_COLLECTION_TITLE: Final = re.compile(
    r"\band other\b|\bstories\b|\btales\b|\bsketches\b|\bmagazine\b|\banthology\b|"
    r"\bvol\.?\s*[\divxlc]+,?\s*no\.\s*\d+",
    re.IGNORECASE,
)
_COLLECTION_AUTHOR: Final = re.compile(r"^various\b", re.IGNORECASE)

_PART_TITLE: Final = re.compile(
    r"\bvol(?:ume)?\.?\s*[\divxlc]+\b|\bpart\s+[\divxlc]+\b|\bbook\s+[\divxlc]+\b|"
    r"\bchapters?\s+[\divxlc]+\s*(?:to|through|[-\u2013\u2014])|\(of \d+\)",
    re.IGNORECASE,
)
_WHOLE_TITLE: Final = re.compile(r"\bcomplete\b", re.IGNORECASE)


def _text(value: object) -> str:
    """A missing author reads back from the catalogue as NaN."""
    return value if isinstance(value, str) else ""


def _not_fiction(book: pd.Series) -> bool:
    headings = book["subjects"].split(";")
    return not any(_FICTION_SUBJECT.search(h) and not _ABOUT_FICTION.search(h) for h in headings)


def _verse_or_drama(book: pd.Series) -> bool:
    return bool(
        _VERSE_OR_DRAMA_SUBJECT.search(book["subjects"])
        or _VERSE_OR_DRAMA_TITLE.search(book["title"])
    )


def _collection(book: pd.Series) -> bool:
    return bool(
        _COLLECTION_SUBJECT.search(book["subjects"])
        or _COLLECTION_TITLE.search(book["title"])
        or _COLLECTION_AUTHOR.search(_text(book["author"]))
    )


def _part(book: pd.Series) -> bool:
    return bool(_PART_TITLE.search(book["title"])) and not _WHOLE_TITLE.search(book["title"])


_RULES: Final[dict[str, Callable[[pd.Series], bool]]] = {
    NOT_FICTION: _not_fiction,
    VERSE_OR_DRAMA: _verse_or_drama,
    COLLECTION: _collection,
    PART: _part,
}


def catalogue_exclusions(catalogue: pd.DataFrame) -> pd.Series:
    """Every reason the catalogue gives to leave each book out, joined by ``"; "``."""

    def reasons(book: pd.Series) -> str:
        return "; ".join(name for name, rule in _RULES.items() if rule(book))

    return catalogue.apply(reasons, axis=1).rename("exclusion")
