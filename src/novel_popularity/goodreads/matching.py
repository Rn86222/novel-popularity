"""Match corpus texts to Goodreads works by title and author.

There is no shared identifier between Project Gutenberg and Goodreads, so the
join is heuristic. It is deliberately conservative: a wrong match attaches the
wrong popularity to a surprisal series, which is a silent data error that no
downstream statistic can detect. Unmatched books are dropped and counted rather
than matched loosely.
"""

from __future__ import annotations

import logging
import re
import unicodedata

import pandas as pd

logger = logging.getLogger(__name__)

_ARTICLES = ("the ", "a ", "an ")
_PUNCTUATION = re.compile(r"[^\w\s]", re.UNICODE)
_WHITESPACE = re.compile(r"\s+")
# Elided rather than spaced: "Alice's" must become "alices", not "alice s".
# Escaped rather than literal: both catalogues use the curly (U+2019) and
# modifier (U+02BC) apostrophes alongside the ASCII one, and the three are
# indistinguishable in source.
_APOSTROPHES = re.compile("['\u2019\u02bc]")
_AMPERSAND = re.compile(r"\s*&\s*")
# Generational and honorific suffixes. Gutenberg writes "Doe, John, Jr." and
# Goodreads "John Doe Jr.", so only the comma-less form reaches the surname rule
# with the suffix still attached; left in, it becomes the key and the pair never
# meets. Single-letter regnal numerals are excluded: "v" and "x" collide with
# initials far more often than they mark a suffix.
_NAME_SUFFIXES = frozenset(
    ("jr", "jnr", "sr", "snr", "ii", "iii", "iv", "vi", "vii", "viii", "esq", "phd", "md")
)


def _fold(text: str) -> str:
    """Strip accents without splitting the letters that carry them.

    NFKD separates each accent into its own combining character, and combining
    marks are not word characters, so punctuation stripping would replace one
    with a space: "Segur" becomes "se gur" and its surname key becomes "gur".
    Dropping the marks instead folds the accented and unaccented spellings of a
    name onto the same key, which is what the two catalogues differ by.
    """
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _as_text(value: object) -> str:
    """Coerce a catalogue field to a string.

    Missing values arrive from pandas as NaN, a float that is *truthy*, so a
    plain falsiness check lets it through and blows up downstream.
    """
    return value if isinstance(value, str) else ""


def normalize_title(title: object) -> str:
    """Reduce a title to a comparable key.

    Drops subtitles after ``;`` or ``:``, leading articles, punctuation and case.
    Gutenberg's "Moby Dick; Or, The Whale" and Goodreads' "Moby-Dick: or, The
    Whale" have to land on the same key.
    """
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
    """Extract a comparable surname.

    Gutenberg writes "Melville, Herman"; Goodreads writes "Herman Melville".
    Only the surname is used, since middle names, initials and suffixes differ
    between the two sources far more often than surnames do.
    """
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
    """Join ``candidates`` to Goodreads works on normalised title and surname.

    Where several *works* share a key — different translations, abridgements or
    school editions of the same novel — the most-rated one is kept, on the same
    reasoning as edition aggregation: it is the version readers actually read.

    Where several *candidates* land on one work, only one survives: the longest,
    since among duplicate digitisations the fullest text is the unabridged one.
    Falling back to the title makes the choice deterministic when no length
    column is given.

    Returns the candidates with work-level columns attached; unmatched rows are
    dropped and reported.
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

    # Gutenberg holds several digitisations of the same novel, all landing on one
    # Goodreads work. Left in, each would carry the same popularity value as a
    # separate observation, and the duplicated titles are the famous ones.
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
