"""Token surprisal summed over sentences, paragraphs or chapters; see docs/pipeline.md."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pandas as pd
from transformers import PreTrainedTokenizerBase

AGGREGATION_VERSION = "last-character-v1"
"""Names the rule assigning tokens to units; recorded with every table written."""

Offsets = npt.NDArray[np.int64]
"""``(n_tokens, 2)`` character ``[start, end)`` of each token in the text."""


def token_offsets(
    tokenizer: PreTrainedTokenizerBase, text: str, token_ids: npt.NDArray[np.int32]
) -> Offsets:
    """Where each scored token lies in ``text``; refuses a tokenization that differs."""
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if not np.array_equal(np.asarray(encoded["input_ids"], dtype=np.int32), token_ids):
        raise ValueError("the tokenizer does not reproduce the scored token ids")
    return np.asarray(encoded["offset_mapping"], dtype=np.int64).reshape(-1, 2)


def unit_of_tokens(offsets: Offsets, spans: Sequence[tuple[int, int]]) -> npt.NDArray[np.int64]:
    """The unit each token belongs to, by its last character; -1 before the first unit.

    A unit owns everything up to where the next one starts, so the separator after it
    (a line break, the space before the next sentence) counts towards it.
    """
    starts = np.asarray([start for start, _ in spans], dtype=np.int64)
    anchor = np.maximum(offsets[:, 1] - 1, offsets[:, 0])
    return np.searchsorted(starts, anchor, side="right") - 1


def aggregate(
    surprisal: npt.NDArray[np.float32],
    offsets: Offsets,
    text: str,
    spans: Sequence[tuple[int, int]],
    *,
    entropy: npt.NDArray[np.float32] | None = None,
) -> pd.DataFrame:
    """One row per unit: total surprisal in nats and the lengths to normalise it by, the
    variance of its tokens' surprisal, and their mean entropy when ``entropy`` is given."""
    unit = unit_of_tokens(offsets, spans)
    pieces = [text[start:end] for start, end in offsets]
    blank = np.asarray([not piece.strip() for piece in pieces], dtype=bool)
    scored = ~np.isnan(surprisal)
    owned = unit >= 0
    values = np.where(scored, surprisal, 0.0).astype(np.float64)

    def per_unit(
        mask: npt.NDArray[np.bool_], weights: npt.NDArray[np.float64] | None = None
    ) -> npt.NDArray[np.float64]:
        counts = np.bincount(
            unit[mask], weights=None if weights is None else weights[mask], minlength=len(spans)
        )
        return counts.astype(np.float64)

    n_tokens = per_unit(owned).astype(np.int64)
    n_scored = per_unit(owned & scored).astype(np.int64)
    total = per_unit(owned & scored, values)
    squares = per_unit(owned & scored, values**2)
    entropy_total = (
        per_unit(owned & scored, np.where(scored, entropy, 0.0).astype(np.float64))
        if entropy is not None
        else np.full(len(spans), np.nan)
    )
    first_token = np.full(len(spans), -1, dtype=np.int64)
    positions = np.flatnonzero(owned)
    first_token[unit[positions][::-1]] = positions[::-1]
    blank_total = per_unit(owned & scored & blank, values)
    starts = np.asarray([start for start, _ in spans], dtype=np.int64)
    ends = np.asarray([end for _, end in spans], dtype=np.int64)
    n_chars = ends - starts
    n_bytes = np.asarray([len(text[a:b].encode("utf-8")) for a, b in spans], dtype=np.int64)
    complete = n_scored == n_tokens
    with np.errstate(divide="ignore", invalid="ignore"):
        return pd.DataFrame(
            {
                "unit": np.arange(len(spans)),
                "start": starts,
                "end": ends,
                "n_tokens": n_tokens,
                "n_scored": n_scored,
                "n_chars": n_chars,
                "n_bytes": n_bytes,
                "surprisal_sum": total,
                "blank_surprisal_sum": blank_total,
                "surprisal_per_token": np.where(n_scored > 0, total / n_scored, np.nan),
                "surprisal_var": np.where(
                    n_scored > 0, squares / n_scored - (total / n_scored) ** 2, np.nan
                ),
                "entropy_per_token": np.where(n_scored > 0, entropy_total / n_scored, np.nan),
                "first_token": first_token,
                "surprisal_per_char": np.where(complete, total / n_chars, np.nan),
                "bits_per_byte": np.where(complete, total / math.log(2) / n_bytes, np.nan),
            }
        )
