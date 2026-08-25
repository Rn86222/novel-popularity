"""Unit length, counted in whatever the writing system offers.

The rule these serve drops headings and page numbers by length. Counting words
does that where words are spaced and silently drops every paragraph where they
are not, which is how an all-Japanese corpus reduces to nothing.
"""

import pytest

from novel_popularity.corpus.units import MIN_UNIT_CHARS, long_enough, spaces_words


@pytest.mark.parametrize(
    "text",
    ["Down the Rabbit-Hole", "the quick brown fox", "1842", "x", ""],
)
def test_latin_text_is_spaced(text: str) -> None:
    assert spaces_words(text)


@pytest.mark.parametrize(
    "text",
    ["吾輩は猫である", "一", "どこで生れたか頓と見当がつかぬ", "彼は Python を書いた"],
)
def test_japanese_text_is_not(text: str) -> None:
    assert not spaces_words(text)


def test_a_latin_word_does_not_make_a_japanese_sentence_spaced() -> None:
    assert not spaces_words("　彼は Python で書いた。")


def test_english_units_are_still_measured_in_words() -> None:
    assert long_enough("one two three four five", min_words=5)
    assert not long_enough("one two three four", min_words=5)


def test_a_japanese_paragraph_is_measured_in_characters() -> None:
    # Four words by any count, and one under .split(): the rule that returns
    # False here is the one that empties a corpus.
    assert long_enough("どこで生れたか頓と見当がつかぬ", min_words=5)


def test_a_chapter_numeral_is_not_long_enough() -> None:
    assert not long_enough("十三", min_words=5)


def test_the_character_threshold_is_inclusive() -> None:
    unit = "あ" * MIN_UNIT_CHARS
    assert long_enough(unit, min_words=5)
    assert not long_enough(unit[:-1], min_words=5)


def test_whitespace_only_text_is_not_long_enough() -> None:
    assert not long_enough("　 \n", min_words=5)
