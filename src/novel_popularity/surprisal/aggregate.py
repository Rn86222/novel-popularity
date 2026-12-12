"""Token surprisal summed over sentences, paragraphs or chapters; see docs/PIPELINE.md."""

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
) -> pd.DataFrame:
    """One row per unit: total surprisal in nats and the lengths to normalise it by."""
    unit = unit_of_tokens(offsets, spans)
    pieces = [text[start:end] for start, end in offsets]
    blank = np.asarray([not piece.strip() for piece in pieces], dtype=bool)
    scored = ~np.isnan(surprisal)

    rows = []
    for index, (start, end) in enumerate(spans):
        mine = unit == index
        values = surprisal[mine & scored].astype(np.float64)
        n_tokens = int(mine.sum())
        n_scored = int(values.size)
        total = float(values.sum())
        n_chars = end - start
        n_bytes = len(text[start:end].encode("utf-8"))
        rows.append(
            {
                "unit": index,
                "start": start,
                "end": end,
                "n_tokens": n_tokens,
                "n_scored": n_scored,
                "n_chars": n_chars,
                "n_bytes": n_bytes,
                "surprisal_sum": total,
                "blank_surprisal_sum": float(
                    surprisal[mine & scored & blank].astype(np.float64).sum()
                ),
                "surprisal_per_token": total / n_scored if n_scored else math.nan,
                "surprisal_per_char": total / n_chars if n_scored == n_tokens else math.nan,
                "bits_per_byte": total / math.log(2) / n_bytes
                if n_scored == n_tokens
                else math.nan,
            }
        )
    return pd.DataFrame(rows)
