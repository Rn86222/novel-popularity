"""Which sentences of a book are measured, their tokens and positions (docs/research-plan.md)."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from novel_popularity.surprisal.aggregate import Offsets, unit_of_tokens

TokenRanges = npt.NDArray[np.int64]
"""``(n_sentences, 2)`` token ``[start, end)`` of each sentence."""


def sentence_token_ranges(offsets: Offsets, spans: Sequence[tuple[int, int]]) -> TokenRanges:
    """Each sentence's tokens, assigned by their last character as in surprisal aggregation."""
    unit = unit_of_tokens(offsets, spans)
    starts = np.searchsorted(unit, np.arange(len(spans)), side="left")
    ends = np.searchsorted(unit, np.arange(len(spans)), side="right")
    return np.stack([starts, ends], axis=1).astype(np.int64)


def first_with_full_context(first_tokens: npt.ArrayLike, context_tokens: int) -> int:
    """Index of the first sentence with at least ``context_tokens`` tokens before it, given
    the position of each sentence's first token in text order; their number if none has."""
    starts = np.asarray(first_tokens)
    eligible = np.flatnonzero(starts >= context_tokens)
    return int(eligible[0]) if len(eligible) else len(starts)


def select_evenly(first: int, n_sentences: int, n_selected: int) -> npt.NDArray[np.int64]:
    """``n_selected`` indices evenly spaced over ``[first, n_sentences)``, or all of them."""
    available = n_sentences - first
    if available <= n_selected:
        return np.arange(first, n_sentences, dtype=np.int64)
    picks = [
        first + math.ceil((j - 0.5) * available / n_selected) - 1 for j in range(1, n_selected + 1)
    ]
    return np.asarray(picks, dtype=np.int64)


_WORD = re.compile(r"\S+")


def word_positions(
    text: str, spans: npt.ArrayLike, origin: int
) -> tuple[npt.NDArray[np.float64], int]:
    """Midpoint of each ``(start, end)`` character span, in words, as a share of the text from
    character ``origin`` (the start of the first sentence with a full context) to its end;
    and the number of words in that stretch."""
    starts = np.asarray([match.start() for match in _WORD.finditer(text)], dtype=np.int64)
    bounds = np.asarray(spans, dtype=np.int64).reshape(-1, 2)
    before = np.searchsorted(starts, bounds, side="left").astype(np.float64)
    first = int(np.searchsorted(starts, origin, side="left"))
    span_words = len(starts) - first
    return (before.mean(axis=1) - first) / span_words, span_words


def paragraph_of(starts: npt.ArrayLike, paragraph_starts: npt.ArrayLike) -> npt.NDArray[np.int64]:
    """Index of the paragraph each character offset in ``starts`` falls in."""
    index = np.searchsorted(np.asarray(paragraph_starts), np.asarray(starts), side="right") - 1
    return index.astype(np.int64)
