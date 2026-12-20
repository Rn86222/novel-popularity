"""Which books are whole, single prose novels: the criteria in docs/pipeline.md.

Each rule names why a book is left out, so every exclusion can be counted and checked.
Catalogue rules read Gutenberg's subjects and titles; body rules read the extracted text.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

import pandas as pd

SELECTION_VERSION: Final = "v6"
"""Part of the corpus label: bump it whenever a rule below changes which books pass."""

NOT_FICTION: Final = "no fiction subject"
VERSE_OR_DRAMA: Final = "verse or drama"
COLLECTION: Final = "collection of works"
PART: Final = "part of a work"
NO_BODY: Final = "no body extracted"
SEPARATE_WORKS: Final = "body holds separate works"
TOO_SHORT: Final = "shorter than the minimum"
TOO_LONG: Final = "longer than the maximum"
DUPLICATE: Final = "another edition of a selected work"

# Condition 2: prose fiction. LC's Subject Headings Manual H 1790 marks fiction by the
# subdivision "--Fiction"/"--Juvenile fiction" or a genre heading ("Sea stories"); all 539
# books titled ": A Novel" carry one. H 1095 makes "--Authorship" and the like topical:
# the book is about fiction.
_FICTION_SUBJECT: Final = re.compile(
    r"\bfiction\b|\bnovels?\b|bildungsroman|"
    r"\b(?:adventure|sea|love|detective and mystery|mystery and detective|western|war|ghost|"
    r"horror|spy|school|humorous|animal|historical|science|domestic|psychological) stories\b",
    re.IGNORECASE,
)
_ABOUT_FICTION: Final = re.compile(
    r"\bauthorship\b|\bbiography\b|history and criticism|\bbibliography\b|"
    r"study and teaching|\bdictionaries\b|\bindexes\b|\bin literature\b",
    re.IGNORECASE,
)

# H 1800 and H 1780: "--Poetry", "Children's poetry", "Novels in verse" mark verse and
# "--Drama" a play, single or collected. "Poetry --Juvenile fiction" is a story about poetry.
_VERSE_OR_DRAMA_SUBJECT: Final = re.compile(
    r"\bpoetry\b|\bpoems\b|\bverse\b|\bballads\b|\bdrama\b|\bplays\b|\btragedies\b|\bcomedies\b",
    re.IGNORECASE,
)
_FICTION_SUBDIVISION: Final = re.compile(r"--\s*(?:juvenile\s+)?fiction\b", re.IGNORECASE)
_VERSE_TITLE: Final = re.compile(r"\bpoems\b", re.IGNORECASE)

# Condition 1: a single work. LCSH enters "Short stories" for collections; Gutenberg also
# gives it to single short stories, but of 20 selected books over 50,000 characters with it,
# 16 were collections. "Fairy tales" stays out: it is on The Water-Babies.
_COLLECTION_SUBJECT: Final = re.compile(
    r"\bshort stories\b|\banthologies\b|\bperiodicals\b", re.IGNORECASE
)
_COLLECTION_TITLE: Final = re.compile(
    r"\band\s+other\b|\b(?:stories|tales|sketches|novelettes|novellas|anthology|magazine)\b|"
    r"\bvol\.?\s*[\divxlc]+,?\s*no\.\s*\d+",
    re.IGNORECASE,
)
_SEVERAL_AUTHORS: Final = re.compile(r"^various\b", re.IGNORECASE)

# Condition 3: the whole work. Gutenberg releases each volume of a set and a "Complete"
# file of all of them (FAQ 2002, V.35); titles mark the volume but follow no fixed form.
_PART_TITLE: Final = re.compile(
    r"\bvol(?:ume)?s?\.?\s*[\divxlc]+\b|\bv\.\s*\d+\b|\bpart\s+[\divxlc]+\b|\bbook\s+[\divxlc]+\b|"
    r"\bchapters?\s+[\divxlc]+\s*(?:to|through|[-\u2013\u2014])|\(of \d+\)",
    re.IGNORECASE,
)
_SERIES_VOLUME: Final = re.compile(
    r"[\s.,;:(\u2014-]+(?:the\s+)?(?:(?:collected|poetical|prose)\s+)?(?:works|novels|writings)\s+of\s+"
    r".*?vol(?:ume)?\.?\s*[\divxlc]+\b|[\s.,;:(\u2014-]+collection\s+of\s+.*?vol\.?\s*[\divxlc]+\b",
    re.IGNORECASE,
)
"""``Le Cocu (Novels of Paul de Kock Volume XVIII)``: a whole work numbered in a series."""
_TITLE_WORD: Final = re.compile(r"\b(?!(?:the|a|an)\b)[a-z]", re.IGNORECASE)


def _without_series_volume(title: str) -> str:
    """The title without a series volume number that follows the work's own title."""
    match = _SERIES_VOLUME.search(title)
    if match is None or not _TITLE_WORD.search(title[: match.start()]):
        return title
    return title[: match.start()] + title[match.end() :]


_WHOLE_TITLE: Final = re.compile(
    r"\bcomplete\b|\bvol(?:ume)?s?\.?\s*1\s*(?:to|-|and)\s*(\d+)\s*\(of\s+\1\)|\bv\.\s*1(?:\s*[-,]\s*\d+)+",
    re.IGNORECASE,
)


def _text(value: object) -> str:
    """A missing author or subject reads back from the catalogue as NaN."""
    return value if isinstance(value, str) else ""


def _headings(book: pd.Series) -> list[str]:
    return _text(book["subjects"]).split(";")


def _not_fiction(book: pd.Series) -> bool:
    return not any(
        _FICTION_SUBJECT.search(h) and not _ABOUT_FICTION.search(h) for h in _headings(book)
    )


def _verse_or_drama(book: pd.Series) -> bool:
    return any(
        _VERSE_OR_DRAMA_SUBJECT.search(h) and not _FICTION_SUBDIVISION.search(h)
        for h in _headings(book)
    ) or bool(_VERSE_TITLE.search(_text(book["title"])))


def _collection(book: pd.Series) -> bool:
    title = _text(book["title"])
    return bool(
        _COLLECTION_SUBJECT.search(_text(book["subjects"]))
        or _COLLECTION_TITLE.search(title)
        or _SEVERAL_AUTHORS.search(_text(book["author"]))
    )


def _part(book: pd.Series) -> bool:
    title = _without_series_volume(_text(book["title"]))
    return bool(_PART_TITLE.search(title)) and not _WHOLE_TITLE.search(title)


_CATALOGUE_RULES: Final[dict[str, Callable[[pd.Series], bool]]] = {
    NOT_FICTION: _not_fiction,
    VERSE_OR_DRAMA: _verse_or_drama,
    COLLECTION: _collection,
    PART: _part,
}


def catalogue_exclusions(catalogue: pd.DataFrame) -> pd.Series:
    """Every reason the catalogue gives to leave each book out, joined by ``"; "``."""

    def reasons(book: pd.Series) -> str:
        return "; ".join(name for name, rule in _CATALOGUE_RULES.items() if rule(book))

    return catalogue.apply(reasons, axis=1).rename("exclusion")


@dataclass(frozen=True)
class BodyProfile:
    """What the extracted body says about a book; see ``gutenberg_html.extract_body``."""

    n_chars: int
    n_words: int
    """Whitespace-separated words: the unit fiction lengths are defined in."""
    failure: str | None
    restarts_under_new_title: int
    bylines_in_body: int


_MAX_BYLINES: Final = 1
"""One name can be the work's own title page; two are an anthology."""


def body_exclusions(
    profile: BodyProfile, *, min_words: int, max_words: int | None = None
) -> list[str]:
    """Reasons the extracted body gives to leave a book out."""
    if profile.failure is not None:
        return [NO_BODY]
    reasons = []
    if profile.restarts_under_new_title or profile.bylines_in_body > _MAX_BYLINES:
        reasons.append(SEPARATE_WORKS)
    if profile.n_words < min_words:
        reasons.append(TOO_SHORT)
    if max_words is not None and profile.n_words > max_words:
        reasons.append(TOO_LONG)
    return reasons


_EDITION_NOISE: Final = re.compile(
    r"\b(?:illustrated|complete|unabridged|edition|the|a|an)\b", re.IGNORECASE
)


def work_key(title: str, author: object) -> str:
    """Title without subtitle or edition words, with the first author: one key per work."""
    main = re.split(r"[:;]|,\s*or\b|\s+or,|\s+\u2014\s+", title, maxsplit=1)[0]
    main = _EDITION_NOISE.sub(" ", main.lower())
    return " ".join(re.findall(r"[a-z0-9]+", main)) + " | " + _text(author).lower()


def drop_duplicates(novels: pd.DataFrame) -> pd.Series:
    """Which rows another edition of the same work supersedes: keep the longest body."""
    keys = [work_key(t, a) for t, a in zip(novels["title"], novels["author"], strict=True)]
    order = novels.assign(_key=keys).sort_values(["_key", "n_chars"], ascending=[True, False])
    return order["_key"].duplicated().reindex(novels.index)
