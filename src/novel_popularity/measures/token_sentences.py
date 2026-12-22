"""S_tok, H_tok and U of every sentence, from the per-sentence table of a scoring run
(docs/research-plan.md)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def token_sentences(units: pd.DataFrame, *, context_tokens: int, text_length: int) -> pd.DataFrame:
    """The sentences from the first one whose tokens all have ``context_tokens`` tokens before
    them, with their measures and positions.

    ``units`` is a table written by :func:`~novel_popularity.pipeline.aggregate_units` for a
    run that stored entropy. A sentence's position runs from the first such sentence's start
    to the end of the text.
    """
    sentences = units[units["level"] == "sentence"].sort_values("unit")
    if sentences["entropy_per_token"].isna().all():
        raise ValueError("the scoring run stored no entropy; score it with --entropy")
    eligible = np.flatnonzero(sentences["first_token"].to_numpy() >= context_tokens)
    if not len(eligible):
        return pd.DataFrame()
    kept = sentences.iloc[eligible[0] :]
    kept = kept[(kept["n_tokens"] > 0) & (kept["n_scored"] == kept["n_tokens"])]
    origin = int(sentences["start"].iloc[eligible[0]])
    middle = (kept["start"].to_numpy() + kept["end"].to_numpy()) / 2
    return pd.DataFrame(
        {
            "sentence": kept["unit"].to_numpy(),
            "start": kept["start"].to_numpy(),
            "end": kept["end"].to_numpy(),
            "n_tokens": kept["n_tokens"].to_numpy(),
            "s_tok": kept["surprisal_per_token"].to_numpy(),
            "h_tok": kept["entropy_per_token"].to_numpy(),
            "u": kept["surprisal_var"].to_numpy(),
            "tau": (middle - origin) / (text_length - origin),
            "text_chars": text_length,
        }
    )
