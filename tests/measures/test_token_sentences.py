"""S_tok, H_tok and U per sentence from a scoring run's unit table."""

from __future__ import annotations

import pandas as pd

from novel_popularity.measures import token_sentences


def test_token_sentences_start_at_the_first_with_full_context() -> None:
    units = pd.DataFrame(
        {
            "level": ["sentence"] * 4 + ["paragraph"],
            "unit": [0, 1, 2, 3, 0],
            "start": [0, 10, 20, 30, 0],
            "end": [10, 20, 30, 40, 40],
            "first_token": [0, 3, 6, 9, 0],
            "n_tokens": [3, 3, 3, 3, 12],
            "n_scored": [2, 3, 3, 3, 11],
            "surprisal_per_token": [1.0, 2.0, 3.0, 4.0, 2.5],
            "entropy_per_token": [1.5, 2.5, 3.5, 4.5, 3.0],
            "surprisal_var": [0.1, 0.2, 0.3, 0.4, 1.0],
        }
    )
    table = token_sentences(units, context_tokens=5, text_length=40)
    assert table["sentence"].tolist() == [2, 3]
    assert table["tau"].tolist() == [0.25, 0.75]
    assert table[["s_tok", "h_tok", "u"]].iloc[0].tolist() == [3.0, 3.5, 0.3]
