"""Which sentences are measured, their tokens and positions."""

from __future__ import annotations

import numpy as np

from novel_popularity.measures import (
    first_with_full_context,
    positions,
    select_evenly,
    sentence_token_ranges,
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


def test_position_runs_from_the_first_measured_sentence_to_the_end() -> None:
    spans = [(0, 10), (10, 20), (20, 30)]
    assert positions([spans[1], spans[2]], 10, 30).tolist() == [0.25, 0.75]
