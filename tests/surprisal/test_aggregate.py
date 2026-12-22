"""Summing token surprisal over units of text."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from novel_popularity.surprisal.aggregate import aggregate, token_offsets, unit_of_tokens

TEXT = "Ab. Cd.\nEf."
SENTENCES = [(0, 3), (4, 7), (8, 11)]
PARAGRAPHS = [(0, 7), (8, 11)]
# Tokens as a tokenizer with leading-space pieces would cut them.
OFFSETS = np.array([[0, 2], [2, 3], [3, 6], [6, 7], [7, 8], [8, 10], [10, 11]])
SURPRISAL = np.array([np.nan, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float32)


def test_a_token_belongs_to_the_unit_of_its_last_character() -> None:
    # " Cd" starts on the space after "Ab." but is part of the second sentence.
    assert unit_of_tokens(OFFSETS, SENTENCES).tolist() == [0, 0, 1, 1, 1, 2, 2]


def test_the_line_break_counts_towards_the_paragraph_it_ends() -> None:
    assert unit_of_tokens(OFFSETS, PARAGRAPHS).tolist() == [0, 0, 0, 0, 0, 1, 1]


def test_sums_and_lengths_per_unit() -> None:
    table = aggregate(SURPRISAL, OFFSETS, TEXT, SENTENCES)
    assert table["surprisal_sum"].tolist() == [1.0, 9.0, 11.0]
    assert table["n_tokens"].tolist() == [2, 3, 2]
    assert table["n_scored"].tolist() == [1, 3, 2]
    assert table["blank_surprisal_sum"].tolist() == [0.0, 4.0, 0.0]


def test_a_unit_holding_the_unscored_first_token_has_no_rate() -> None:
    table = aggregate(SURPRISAL, OFFSETS, TEXT, SENTENCES)
    assert np.isnan(table["surprisal_per_char"].to_numpy()[0])
    assert table.loc[1, "surprisal_per_char"] == pytest.approx(9.0 / 3)


def test_bits_per_byte_counts_utf8_bytes() -> None:
    text = "x é"
    offsets = np.array([[0, 1], [1, 3]])
    surprisal = np.array([np.nan, math.log(2) * 3], dtype=np.float32)
    table = aggregate(surprisal, offsets, text, [(0, 1), (2, 3)])
    # "é" is two bytes: three bits over two bytes.
    assert table.loc[1, "bits_per_byte"] == pytest.approx(1.5)


class Tokenizer:
    def __call__(self, text: str, **_: object) -> dict[str, list[Any]]:
        return {"input_ids": [7, 8], "offset_mapping": [(0, 1), (1, 2)]}


def test_a_tokenization_that_differs_from_the_scored_one_is_refused() -> None:
    with pytest.raises(ValueError, match="does not reproduce"):
        token_offsets(Tokenizer(), "ab", np.array([7, 9], dtype=np.int32))  # type: ignore[arg-type]  # a stand-in with the one method used


def test_variance_entropy_and_first_token_per_unit() -> None:
    entropy = np.array([np.nan, 0.5, 1.0, 2.0, 3.0, 4.0, 4.0], dtype=np.float32)
    table = aggregate(SURPRISAL, OFFSETS, TEXT, SENTENCES, entropy=entropy)
    # The second sentence holds tokens 2-4 with surprisal 2, 3, 4.
    assert table.loc[1, "surprisal_var"] == pytest.approx(2 / 3)
    assert table.loc[1, "entropy_per_token"] == pytest.approx(2.0)
    assert table["first_token"].tolist() == [0, 2, 5]
    assert np.isnan(aggregate(SURPRISAL, OFFSETS, TEXT, SENTENCES)["entropy_per_token"]).all()
