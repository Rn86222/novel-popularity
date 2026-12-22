"""Which sentences are measured, their tokens and positions."""

from __future__ import annotations

import numpy as np

from novel_popularity.measures import (
    first_with_full_context,
    paragraph_of,
    select_evenly,
    sentence_token_ranges,
    word_positions,
)


def test_selection_spreads_evenly_and_keeps_everything_when_short() -> None:
    assert select_evenly(0, 10, 5).tolist() == [0, 2, 4, 6, 8]
    assert select_evenly(3, 13, 2).tolist() == [5, 10]
    assert select_evenly(2, 5, 10).tolist() == [2, 3, 4]


def test_sentences_starting_inside_the_first_context_are_skipped() -> None:
    starts = np.array([0, 3, 6, 9])
    assert first_with_full_context(starts, 5) == 2
    assert first_with_full_context(starts, 6) == 2
    assert first_with_full_context(starts, 20) == 4


def test_a_sentence_owns_the_tokens_that_end_in_it() -> None:
    # "Ab. Cd." tokenised as "Ab", ".", " Cd", "."
    offsets = np.array([[0, 2], [2, 3], [3, 6], [6, 7]])
    assert sentence_token_ranges(offsets, [(0, 3), (4, 7)]).tolist() == [[0, 2], [2, 4]]


def test_positions_are_shares_of_the_words_from_the_origin_on() -> None:
    text = "One two. Three four five. Six seven eight."
    tau, span_words = word_positions(text, [(9, 25), (26, 42)], 9)
    # Six words from "Three" on: the sentences span words 0-3 and 3-6.
    assert span_words == 6
    assert tau.tolist() == [0.25, 0.75]


def test_a_sentence_belongs_to_the_paragraph_it_starts_in() -> None:
    assert paragraph_of([0, 5, 12, 30], [0, 10, 30]).tolist() == [0, 0, 1, 2]
