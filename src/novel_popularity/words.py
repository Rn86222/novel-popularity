"""Word-level surprisal split into word rarity and predictability from context.

Design and choices: docs/STYLE_PREDICTABILITY.md.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from novel_popularity.geco import normalise

Ids = npt.NDArray[np.int64]
Keys = npt.NDArray[np.uint64]
Mask = npt.NDArray[np.bool_]
Vector = npt.NDArray[np.float64]

MAX_PIECES = 32
"""Tokens of a word that enter its key. Longer runs (URLs, dashes) are truncated."""

_PRIME = np.uint64(1_000_003)


@dataclass(frozen=True)
class TokenTable:
    """What the split needs to know about each vocabulary entry."""

    texts: tuple[str, ...]
    starts_word: Mask
    has_alpha: Mask
    lower: Ids

    @classmethod
    def from_texts(cls, texts: Sequence[str]) -> TokenTable:
        """From each token's decoded text, indexed by token id.

        A token opens a word when it begins with whitespace or has no letter, so
        punctuation stands as its own word. ``lower`` maps a token to the token whose
        text is its lowercase form, where the vocabulary has one.
        """
        by_text: dict[str, int] = {}
        for i, text in enumerate(texts):
            by_text.setdefault(text, i)
        has_alpha = np.array([any(c.isalpha() for c in t) for t in texts], dtype=bool)
        starts = np.array([t[:1].isspace() for t in texts], dtype=bool) | ~has_alpha
        lower = np.array([by_text.get(t.lower(), i) for i, t in enumerate(texts)], dtype=np.int64)
        return cls(tuple(texts), starts, has_alpha, lower)


@dataclass(frozen=True)
class Words:
    """The words of one token sequence."""

    keys: Keys
    first: Ids
    alpha: Mask


def split_words(ids: Ids, table: TokenTable, *, fold_case: bool = False) -> Words:
    """Group tokens into words and give each word a key equal across its occurrences."""
    if ids.size == 0:
        raise ValueError("no tokens")
    starts = table.starts_word[ids].copy()
    starts[0] = True
    word = np.cumsum(starts) - 1
    first = np.flatnonzero(starts).astype(np.int64)
    position = np.arange(ids.size) - first[word]
    source = (table.lower[ids] if fold_case else ids).astype(np.uint64)
    kept = position < MAX_PIECES
    # Wrapping uint64 arithmetic: a deterministic hash, collisions negligible at this size.
    terms = (source[kept] + np.uint64(1)) * (_PRIME ** position[kept].astype(np.uint64))
    keys = np.zeros(first.size, dtype=np.uint64)
    np.add.at(keys, word[kept], terms)
    alpha = np.zeros(first.size, dtype=bool)
    np.logical_or.at(alpha, word, table.has_alpha[ids])
    return Words(keys, first, alpha)


def word_text(ids: Ids, words: Words, index: int, table: TokenTable) -> str:
    """The text of one word."""
    end = words.first[index + 1] if index + 1 < words.first.size else ids.size
    return "".join(table.texts[i] for i in ids[words.first[index] : end]).strip()


def word_sums(values: Vector, words: Words) -> Vector:
    """Per-word sum of a per-token quantity."""
    return np.add.reduceat(values, words.first)


def near_repeat(words: Words, window: int | None) -> Mask:
    """Whether the same word began within ``window`` tokens before this one."""
    if window is None:
        return np.zeros(words.first.size, dtype=bool)
    order = np.lexsort((words.first, words.keys))
    keys, first = words.keys[order], words.first[order]
    same = np.r_[False, keys[1:] == keys[:-1]]
    gap = np.where(same, first - np.r_[0, first[:-1]], np.iinfo(np.int64).max)
    near = np.empty(words.first.size, dtype=bool)
    near[order] = gap <= window
    return near


@dataclass(frozen=True)
class Lexicon:
    """Word counts over a corpus."""

    counts: pd.Series
    total: int

    @classmethod
    def from_books(cls, keys: Iterable[Keys]) -> Lexicon:
        """Counts each book's words as it arrives, so a generator keeps memory flat."""
        tallies = [
            pd.Series(c, index=u) for u, c in (np.unique(k, return_counts=True) for k in keys)
        ]
        counts = pd.concat(tallies).groupby(level=0).sum()
        return cls(counts, int(counts.sum()))


def rarity(keys: Keys, lexicon: Lexicon) -> Vector:
    """``-log p(w)`` with the book's own occurrences left out, add-one smoothed."""
    own = pd.Series(keys).value_counts()
    corpus = lexicon.counts.reindex(keys).fillna(0).to_numpy(dtype=np.float64)
    mine = own.reindex(keys).to_numpy(dtype=np.float64)
    denominator = lexicon.total - keys.size + lexicon.counts.size
    return np.asarray(np.log(denominator) - np.log(corpus - mine + 1.0), dtype=np.float64)


def _mean(values: Vector) -> float:
    """NaN for an empty selection, without numpy's warning."""
    return float(values.mean()) if values.size else float("nan")


def book_split(
    ids: Ids,
    surprisal: Vector,
    table: TokenTable,
    lexicon: Lexicon,
    *,
    window: int | None,
    fold_case: bool = False,
    block: int = 1024,
) -> dict[str, float]:
    """``U`` and ``G`` for one book, and the same over alternating token blocks.

    ``surprisal`` is aligned with ``ids``; its NaN first position drops that word.
    """
    words = split_words(ids, table, fold_case=fold_case)
    s = word_sums(surprisal, words)
    u = rarity(words.keys, lexicon)
    used = words.alpha & np.isfinite(s) & ~near_repeat(words, window)
    if not used.any():
        raise ValueError("no word qualifies")
    g = u - s
    even = (words.first // block) % 2 == 0
    return {
        "U": float(u[used].mean()),
        "G": float(g[used].mean()),
        "U_even": _mean(u[used & even]),
        "U_odd": _mean(u[used & ~even]),
        "G_even": _mean(g[used & even]),
        "G_odd": _mean(g[used & ~even]),
        "n_words": int(words.first.size),
        "share_used": float(used.mean()),
    }


def lexicon_share(ids: Ids, table: TokenTable, known: set[str], *, n_sample: int = 2000) -> float:
    """Share of evenly spaced alphabetic words whose normalised form is in ``known``."""
    words = split_words(ids, table)
    alphabetic = np.flatnonzero(words.alpha)
    if alphabetic.size == 0:
        raise ValueError("no alphabetic word")
    picks = alphabetic[
        np.linspace(0, alphabetic.size - 1, min(n_sample, alphabetic.size)).astype(int)
    ]
    forms = [normalise(word_text(ids, words, int(i), table)) for i in picks]
    return float(np.mean([f in known for f in forms]))
