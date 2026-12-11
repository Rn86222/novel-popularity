"""Match corpus texts to Goodreads works by normalised title and author surname."""

from __future__ import annotations

import logging
import re
import unicodedata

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


def match_to_works(
    candidates: pd.DataFrame,
    works: pd.DataFrame,
    *,
    title_column: str = "title",
    author_column: str = "author",
    text_length_column: str | None = "n_chars",
) -> pd.DataFrame:
    """Join ``candidates`` to Goodreads works; unmatched rows are dropped.

    Among works sharing a key the most-rated is kept; among candidates landing on
    one work, the longest text.
    """
    if text_length_column and text_length_column not in candidates.columns:
        text_length_column = None
    left = candidates.copy()
    left["_title_key"] = left[title_column].map(normalize_title)
    left["_author_key"] = left[author_column].map(normalize_author)

    right = works.copy()
    source_title = "title_without_series" if "title_without_series" in right else "title"
    right["_title_key"] = right[source_title].fillna("").map(normalize_title)
    right["_author_key"] = right["author_name"].map(normalize_author)

    right = right.sort_values("ratings_count", ascending=False).drop_duplicates(
        subset=["_title_key", "_author_key"], keep="first"
    )

    merged = left.merge(right, on=["_title_key", "_author_key"], how="left", suffixes=("", "_gr"))
    matched = merged[merged["work_id"].notna()].drop(columns=["_title_key", "_author_key"])
    n_unmatched = len(left) - len(matched)

    # Several digitisations of one novel would otherwise count as separate books.
    n_duplicates = int(matched["work_id"].duplicated().sum())
    matched = matched.sort_values(text_length_column or title_column).drop_duplicates(
        subset="work_id", keep="last"
    )

    logger.info(
        "matched %d of %d candidates (%d unmatched, %d duplicate works collapsed)",
        len(matched),
        len(left),
        n_unmatched,
        n_duplicates,
    )
    return matched.reset_index(drop=True)
