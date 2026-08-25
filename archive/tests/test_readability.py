"""Behaviour of the readability features, against texts with known properties."""

from __future__ import annotations

import numpy as np
import pytest

from novel_popularity.features.readability import (
    TTR_WINDOW,
    _syllables,
    readability_features,
    readability_names,
)

SIMPLE = "The cat sat on the mat. The dog ran. A bird flew by. " * 200
COMPLEX = (
    "Notwithstanding the extraordinary circumstances surrounding the "
    "aforementioned deliberations, the participants nevertheless maintained "
    "their previously articulated positions regarding the constitutional "
    "implications of the proposed legislative amendments. " * 60
)


def test_simple_prose_scores_easier_than_complex() -> None:
    """The index has a published direction: higher is easier."""
    assert (
        readability_features(SIMPLE)["flesch_reading_ease"]
        > readability_features(COMPLEX)["flesch_reading_ease"]
    )


def test_long_sentences_lower_the_score() -> None:
    short = "He went home. She came back. They ate food. " * 100
    long = "He went home and she came back and they ate food and then " * 100 + "."
    assert (
        readability_features(short)["words_per_sentence"]
        < readability_features(long)["words_per_sentence"]
    )
    assert (
        readability_features(short)["flesch_reading_ease"]
        > readability_features(long)["flesch_reading_ease"]
    )


def test_syllable_count_on_known_words() -> None:
    assert _syllables("cat") == 1
    assert _syllables("water") == 2
    assert _syllables("beautiful") == 3
    assert _syllables("make") == 1  # trailing silent e


def test_syllables_are_never_zero() -> None:
    """A word of consonants must not divide the Flesch score by nothing."""
    assert _syllables("rhythm") >= 1
    assert _syllables("x") >= 1


def _distinct_words(n: int) -> list[str]:
    """``n`` distinct alphabetic words.

    Alphabetic on purpose: the word pattern matches letters only, so "word1" and
    "word2" both reduce to "word" and a vocabulary built that way has one type
    in it. An earlier version of these tests did exactly that and passed for the
    wrong reason.
    """
    letters = "abcdefghijklmnopqrstuvwxyz"
    words = []
    for i in range(n):
        first, second, third = i // 676, (i // 26) % 26, i % 26
        words.append(letters[first] + letters[second] + letters[third])
    return words


def test_type_token_ratio_does_not_fall_with_length() -> None:
    """A whole-book ratio measures length; a windowed one must not.

    Vocabulary saturates, so the naive ratio drops as a book grows and would
    smuggle book length into the model — the defect that has already reached
    this project's results three times through other features.
    """
    vocabulary = _distinct_words(900)
    passage = " ".join(vocabulary[i % 900] for i in range(TTR_WINDOW * 2)) + "."
    doubled = passage + " " + passage
    assert readability_features(passage)["type_token_ratio"] == pytest.approx(
        readability_features(doubled)["type_token_ratio"], rel=0.05
    )


def test_repetition_lowers_the_type_token_ratio() -> None:
    varied = " ".join(_distinct_words(2_000)) + "."
    repeated = " ".join("word" for _ in range(2_000)) + "."
    assert (
        readability_features(varied)["type_token_ratio"]
        > readability_features(repeated)["type_token_ratio"]
    )


def test_dialogue_raises_the_quote_rate() -> None:
    plain = "He walked into the room and looked around slowly. " * 50
    spoken = '"Hello," he said. "How are you today?" she asked. ' * 50
    assert readability_features(spoken)["quote_rate"] > readability_features(plain)["quote_rate"]


def test_degenerate_text_is_missing_rather_than_zero() -> None:
    for text in ("", "   ", "12345"):
        values = readability_features(text)
        assert all(np.isnan(v) for v in values.values()), text


def test_names_are_stable_and_complete() -> None:
    names = readability_names()
    assert names == sorted(names)
    assert set(names) == set(readability_features(SIMPLE))
