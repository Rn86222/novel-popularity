"""S_tok, H_tok and U of every sentence, from the per-sentence table of a scoring run
(docs/research-plan.md)."""

from __future__ import annotations

import pandas as pd

from .selection import first_with_full_context, paragraph_of, word_positions


def token_sentences(units: pd.DataFrame, *, text: str, context_tokens: int) -> pd.DataFrame:
    """The sentences from the first one whose tokens all have ``context_tokens`` tokens before
    them, with their measures, positions in words and paragraphs.

    ``units`` is a table written by :func:`~novel_popularity.pipeline.aggregate_units` for a
    run that stored entropy, over ``text``.
    """
    sentences = units[units["level"] == "sentence"].sort_values("unit")
    if sentences["entropy_per_token"].isna().all():
        raise ValueError("the scoring run stored no entropy; score it with --entropy")
    first = first_with_full_context(sentences["first_token"], context_tokens)
    if first == len(sentences):
        return pd.DataFrame()
    kept = sentences.iloc[first:]
    kept = kept[(kept["n_tokens"] > 0) & (kept["n_scored"] == kept["n_tokens"])]
    origin = int(sentences["start"].iloc[first])
    tau, span_words = word_positions(text, kept[["start", "end"]].to_numpy(), origin)
    paragraphs = units.loc[units["level"] == "paragraph", "start"].sort_values().to_numpy()
    return pd.DataFrame(
        {
            "sentence": kept["unit"].to_numpy(),
            "start": kept["start"].to_numpy(),
            "end": kept["end"].to_numpy(),
            "paragraph": paragraph_of(kept["start"].to_numpy(), paragraphs),
            "n_tokens": kept["n_tokens"].to_numpy(),
            "s_tok": kept["surprisal_per_token"].to_numpy(),
            "h_tok": kept["entropy_per_token"].to_numpy(),
            "u": kept["surprisal_var"].to_numpy(),
            "tau": tau,
            "span_words": span_words,
            "text_chars": len(text),
        }
    )
