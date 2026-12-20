"""Match corpus texts to Goodreads works by normalised title and the author's name."""

from __future__ import annotations

import logging
import re
import unicodedata
from difflib import SequenceMatcher

import pandas as pd

logger = logging.getLogger(__name__)

_ARTICLES = ("the ", "a ", "an ")
_PUNCTUATION = re.compile(r"[^\w\s]", re.UNICODE)
_WHITESPACE = re.compile(r"\s+")
# "Alice's" -> "alices". ASCII, curly and modifier apostrophes all occur.
_APOSTROPHES = re.compile("['\u2019\u02bc]")
_AMPERSAND = re.compile(r"\s*&\s*")
# Suffixes such as "Jr." that would otherwise be taken for the surname.
_NAME_SUFFIXES = frozenset(
    ("jr", "jnr", "sr", "snr", "ii", "iii", "iv", "vi", "vii", "viii", "esq", "phd", "md")
)


def _fold(text: str) -> str:
    """Strip accents, so that accented and plain spellings of a name share a key."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _as_text(value: object) -> str:
    """A catalogue field as a string; NaN becomes empty."""
    return value if isinstance(value, str) else ""


def normalize_title(title: object) -> str:
    """A title without subtitle, leading article, punctuation or case."""
    text = _fold(_as_text(title)).lower()
    text = re.split(r"[;:(]", text, maxsplit=1)[0]
    text = _APOSTROPHES.sub("", text)
    text = _AMPERSAND.sub(" and ", text)
    text = _PUNCTUATION.sub(" ", text)
    text = _WHITESPACE.sub(" ", text).strip()
    for article in _ARTICLES:
        if text.startswith(article):
            text = text[len(article) :]
            break
    return text


def normalize_author(name: object) -> str:
    """The surname, from "Melville, Herman" or "Herman Melville"."""
    name_text = _as_text(name)
    if not name_text:
        return ""
    text = _fold(name_text).lower()
    text = _PUNCTUATION.sub(" ", text.split(",")[0] if "," in name_text else text)
    tokens = _WHITESPACE.sub(" ", text).strip().split()
    while len(tokens) > 1 and tokens[-1] in _NAME_SUFFIXES:
        tokens.pop()
    return tokens[-1] if tokens else ""


_WORD = re.compile(r"[a-z]+")
_BRACKETED = re.compile(r"\[[^\]]*\]")
# Titles, honorifics and name particles, which say nothing about which person it is.
_NOT_GIVEN_NAMES = _NAME_SUFFIXES | frozenset(
    (
        "mr", "mrs", "miss", "ms", "lady", "lord", "sir", "dame", "baron", "baroness",
        "count", "countess", "comtesse", "duchesse", "captain", "capt", "major", "colonel",
        "col", "general", "rev", "dr", "prof", "de", "du", "von", "van", "der", "la", "le",
    )
)  # fmt: skip
_VOLUME = re.compile(
    r"\bvol(?:ume)?\.?\s*(?:[ivxlc]+|\d+|one|two|three|four|five|six)\b"
    r"(?!\s*(?:-|to|and|&|,)\s*(?:[ivxlc]+|\d+))"
)

SIMILAR_NAME = 0.7
"""Spellings of one given name (``Maksim``, ``Maxim``) at least this similar are the same name."""


def catalogue_given_names(author: object) -> tuple[str, ...] | None:
    """Given names from ``Surname, Given (Full), years [role]``; None if it names no one's own."""
    text = _BRACKETED.sub("", _fold(_as_text(author)).lower())
    parts = [p.strip() for p in text.split(",") if p.strip() and not re.search(r"\d", p)]
    rest = parts[1:]
    # "Wood, Henry, Mrs.": the given name is her husband's.
    if any(_WORD.findall(part) == ["mrs"] for part in rest):
        return None
    names = tuple(t for t in _WORD.findall(" ".join(rest)) if t not in _NOT_GIVEN_NAMES)
    return names or None


def goodreads_given_names(name: object) -> tuple[str, ...] | None:
    """Given names from ``Given Surname`` (or ``Surname, Given``); None if it names no one's own."""
    if "," in _as_text(name):
        return catalogue_given_names(name)
    tokens = _WORD.findall(_fold(_as_text(name)).lower())
    while len(tokens) > 1 and tokens[-1] in _NAME_SUFFIXES:
        tokens.pop()
    if not tokens or tokens[0] == "mrs":
        return None
    names = tuple(t for t in tokens[:-1] if t not in _NOT_GIVEN_NAMES)
    return names or None


def _same_name(left: str, right: str) -> bool:
    if left == right:
        return True
    if left[0] != right[0]:
        return False
    if len(left) == 1 or len(right) == 1:
        return True
    return SequenceMatcher(None, left, right).ratio() >= SIMILAR_NAME


def same_given_names(left: tuple[str, ...] | None, right: tuple[str, ...] | None) -> bool:
    """Whether two sets of given names can belong to one person; unknown ones always can."""
    if left is None or right is None:
        return True
    return any(_same_name(a, b) for a in left for b in right)


_ADAPTATION_TITLE = re.compile(r"\bgraphic novel\b|\bclassics illustrated\b")


def names_an_adaptation(title: object) -> bool:
    """Whether a Goodreads title names a comic adaptation."""
    return bool(_ADAPTATION_TITLE.search(_fold(_as_text(title)).lower()))


def names_a_volume(title: object) -> bool:
    """Whether a Goodreads title is one volume of a work (``Doctor Thorne: Volume III``)."""
    return bool(_VOLUME.search(_fold(_as_text(title)).lower()))


MATCHING_VERSION = "title-author-v2"
"""Bump when a rule above or in :func:`match_to_works` changes."""

MATCHED = "matched"
NO_WORK = "no work with this title and author"
SAME_WORK = "another book matched the same work"


def candidate_pairs(
    candidates: pd.DataFrame,
    works: pd.DataFrame,
    *,
    title_column: str = "title",
    author_column: str = "author",
) -> pd.DataFrame:
    """Every (candidate row, work, Goodreads author) sharing title and surname, with both tests."""
    left = pd.DataFrame(
        {
            "row": range(len(candidates)),
            "_title_key": candidates[title_column].map(normalize_title).to_numpy(),
            "_author_key": candidates[author_column].map(normalize_author).to_numpy(),
            "given": candidates[author_column].map(catalogue_given_names).to_numpy(),
        }
    )
    source_title = "title_without_series" if "title_without_series" in works else "title"
    if "author_names" in works:
        names = works["author_names"].where(
            works["author_names"].map(len) > 0, works["author_name"].map(lambda n: [n])
        )
    else:
        names = works["author_name"].map(lambda n: [n])
    right = pd.DataFrame(
        {
            "work_id": works["work_id"].to_numpy(),
            "_title_key": works[source_title].map(normalize_title).to_numpy(),
            "matched_author": names.to_numpy(),
            "volume": (
                works[source_title].map(names_a_volume)
                | works.get("title", works[source_title]).map(names_a_volume)
            ).to_numpy(),
            "adaptation": (
                works.get("adapted", pd.Series(False, index=works.index)).fillna(False)
                | works.get("title", works[source_title]).map(names_an_adaptation)
            ).to_numpy(),
            "ratings_count": works["ratings_count"].to_numpy(),
        }
    )
    right = right[right["_title_key"].isin(set(left["_title_key"]))].explode("matched_author")
    right["_author_key"] = right["matched_author"].map(normalize_author)
    pairs = left.merge(right, on=["_title_key", "_author_key"]).drop(
        columns=["_title_key", "_author_key"]
    )
    pairs["same_person"] = [
        same_given_names(given, goodreads_given_names(name))
        for given, name in zip(pairs["given"], pairs["matched_author"], strict=True)
    ]
    return pairs


def match_to_works(
    candidates: pd.DataFrame,
    works: pd.DataFrame,
    *,
    title_column: str = "title",
    author_column: str = "author",
    text_length_column: str | None = "n_chars",
) -> pd.DataFrame:
    """Every candidate with the Goodreads work sharing its title and author; ``match`` says how.

    A work matches if one of its writers has the candidate's surname and compatible given
    names, and it is neither one volume nor an adaptation. Among such works the most-rated is
    taken; among candidates landing on one work, the longest text is ``MATCHED`` and the rest
    ``SAME_WORK``.
    """
    if text_length_column and text_length_column not in candidates.columns:
        text_length_column = None
    pairs = candidate_pairs(
        candidates, works, title_column=title_column, author_column=author_column
    )
    n_works = pairs.groupby("row")["work_id"].nunique()
    chosen = (
        pairs[pairs["same_person"] & ~pairs["volume"] & ~pairs["adaptation"]]
        .sort_values("ratings_count", ascending=False, kind="stable")
        .drop_duplicates("row")
        .set_index("row")[["work_id", "matched_author"]]
    )
    merged = candidates.reset_index(drop=True).join(chosen)
    merged["n_works_with_key"] = n_works.reindex(merged.index, fill_value=0).to_numpy()
    merged = merged.merge(works, on="work_id", how="left", suffixes=("", "_gr"))

    has_work = merged["work_id"].notna()
    order = merged[has_work].sort_values(text_length_column or title_column, kind="stable")
    kept = order.drop_duplicates(subset="work_id", keep="last").index
    merged["match"] = NO_WORK
    merged.loc[has_work, "match"] = SAME_WORK
    merged.loc[kept, "match"] = MATCHED

    logger.info("%s", merged["match"].value_counts().to_dict())
    return merged
