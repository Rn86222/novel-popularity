"""S_tok, H_tok and U per sentence from a scoring run's unit table."""

from __future__ import annotations

import pandas as pd

from novel_popularity.measures import token_sentences


def test_token_sentences_start_at_the_first_with_full_context() -> None:
    text = "aa bb. cc dd. ee ff. gg hh."
    units = pd.DataFrame(
        {
            "level": ["sentence"] * 4 + ["paragraph"] * 2,
            "unit": [0, 1, 2, 3, 0, 1],
            "start": [0, 7, 14, 21, 0, 14],
            "end": [6, 13, 20, 27, 13, 27],
            "first_token": [0, 3, 6, 9, 0, 6],
            "n_tokens": [3, 3, 3, 3, 6, 6],
            "n_scored": [2, 3, 3, 3, 5, 6],
            "surprisal_per_token": [1.0, 2.0, 3.0, 4.0, 2.5, 3.5],
            "entropy_per_token": [1.5, 2.5, 3.5, 4.5, 3.0, 4.0],
            "surprisal_var": [0.1, 0.2, 0.3, 0.4, 1.0, 1.0],
        }
    )
    table = token_sentences(units, text=text, context_tokens=5)
    assert table["sentence"].tolist() == [2, 3]
    assert table["tau"].tolist() == [0.25, 0.75]
    assert table["span_words"].tolist() == [4, 4]
    assert table["paragraph"].tolist() == [1, 1]
    assert table[["s_tok", "h_tok", "u"]].iloc[0].tolist() == [3.0, 3.5, 0.3]
