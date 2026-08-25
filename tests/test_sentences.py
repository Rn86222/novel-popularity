"""Each case here is a real artifact measured in the corpus, not an invented one.

The segmenter itself is exercised in ``tests/test_sentences_gpu.py``, which needs
a GPU. What is exercised here is everything that turns its output into text: the
sentence ends are handed in, so a disagreement between model and assembly stays
diagnosable.
"""

from __future__ import annotations

import pytest

from novel_popularity.corpus.sentences import (
    MIN_UNIT_WORDS,
    Flattened,
    assemble,
    flatten,
    is_prose,
    sentence_ends,
)

# Pride and Prejudice (gutenberg 1342) verbatim. Every line here is followed by a
# blank line, so the blank line is the wrap and the single newline is the
# paragraph break -- the shape 59.7% of this corpus has.
WRAPPED = (
    "cape the acquaintance now.”\r\n"
    "The astonishment of the ladies was just what he wished—that of Mrs.\r\n\r\n"
    "Bennet perhaps surpassing the rest; though when the first tumult of joy\r\n\r\n"
    "was over, she began to declare that it was what she had expected all the\r\n\r\n"
    "while.\r\n"
    "“How good it was in you, my dear Mr. Bennet!"
)


def ends_after(text: str, *tails: str) -> frozenset[int]:
    """Sentence ends stated as the text they end with, as SaT would place them."""
    return frozenset(text.index(tail) + len(tail) - 1 for tail in tails)


class TestFlatten:
    def test_every_whitespace_run_becomes_one_space(self) -> None:
        assert flatten("one   two \t three\r\n\r\nfour").text == "one two three four"

    def test_runs_holding_a_newline_are_candidate_breaks(self) -> None:
        flattened = flatten("a b\r\n\r\nc\nd")
        assert flattened.text == "a b c d"
        assert flattened.break_positions == (3, 5)

    def test_a_space_inside_a_line_is_not_a_candidate(self) -> None:
        # No Gutenberg text starts a paragraph mid-line, so only runs holding a
        # newline can encode a paragraph break.
        assert flatten("one two three").break_positions == ()

    def test_leading_and_trailing_whitespace_leave_no_candidate(self) -> None:
        flattened = flatten("\r\n\r\n  prose here \r\n")
        assert flattened.text == "prose here"
        assert flattened.break_positions == ()

    def test_an_empty_text_flattens_to_nothing(self) -> None:
        assert flatten("") == Flattened("", ())


class TestSentenceEnds:
    def test_offsets_point_at_the_last_character_of_each_segment(self) -> None:
        segments = ["He left. ", "She stayed."]
        text = "".join(segments)
        ends = sentence_ends(segments)
        assert sorted(ends) == [7, 19]
        assert [text[index] for index in sorted(ends)] == [".", "."]

    def test_trailing_whitespace_is_not_the_end_of_a_sentence(self) -> None:
        assert sentence_ends(["Yes.   "]) == frozenset({3})

    def test_empty_segments_contribute_nothing(self) -> None:
        # Offsets are against the concatenation, so the blank segment still
        # advances it: "" + "  " + "Yes." puts the period at 5.
        assert sentence_ends(["", "  ", "Yes."]) == frozenset({5})


class TestAssemble:
    def test_a_wrap_that_is_not_a_sentence_end_becomes_a_space(self) -> None:
        # The case the blank-line rule gets wrong: it splits "Mrs." from
        # "Bennet", and so does any rule that reads the period as a sentence end.
        flattened = flatten(WRAPPED)
        ends = ends_after(flattened.text, "acquaintance now.”", "while.")
        prose = assemble(flattened, ends)
        assert "that of Mrs. Bennet perhaps surpassing" in prose.text

    def test_a_line_break_on_a_sentence_end_becomes_a_paragraph_break(self) -> None:
        flattened = flatten(WRAPPED)
        ends = ends_after(flattened.text, "acquaintance now.”", "while.")
        prose = assemble(flattened, ends)
        assert prose.text.count("\n") == 2
        assert prose.text.startswith("cape the acquaintance now.”\nThe astonishment")
        assert prose.text.endswith("while.\n“How good it was in you, my dear Mr. Bennet!")

    def test_characters_survive_apart_from_whitespace(self) -> None:
        flattened = flatten(WRAPPED)
        prose = assemble(flattened, ends_after(flattened.text, "while."))
        assert prose.text.replace("\n", " ") == flattened.text

    def test_the_unit_a_dropped_one_sat_between_still_reads_on(self) -> None:
        raw = "He left the room.\r\n\r\nCHAPTER II\r\n\r\nShe stayed behind."
        flattened = flatten(raw)
        ends = ends_after(flattened.text, "He left the room.", "CHAPTER II")
        assert assemble(flattened, ends).text == "He left the room.\nShe stayed behind."

    def test_sentence_ends_are_reported_against_the_assembled_text(self) -> None:
        raw = "CONTENTS\r\n\r\nHe left. She stayed.\r\n\r\nHe returned."
        flattened = flatten(raw)
        ends = ends_after(flattened.text, "CONTENTS", "He left.", "She stayed.", "He returned.")
        prose = assemble(flattened, ends)
        assert prose.text == "He left. She stayed.\nHe returned."
        assert prose.n_sentences == 3
        assert [prose.text[index] for index in prose.sentence_ends] == [".", ".", "."]
        assert prose.sentence_ends == (7, 19, 32)

    def test_a_final_sentence_the_text_cuts_off_still_ends(self) -> None:
        # A book ends mid-sentence more often than not: the last thing in the
        # file is a colophon the filter drops, and what precedes it was cut.
        flattened = flatten("She was halfway through the door when")
        prose = assemble(flattened, frozenset())
        assert prose.text == "She was halfway through the door when"
        assert prose.sentence_ends == (36,)

    def test_an_empty_text_yields_nothing(self) -> None:
        prose = assemble(flatten(""), frozenset())
        assert prose.text == ""
        assert prose.sentence_ends == ()


class TestIsProse:
    @pytest.mark.parametrize(
        "unit",
        [
            "Down the Rabbit-Hole",  # a table-of-contents line in 60% of the books
            "CHAPTER I.Down the Rabbit-Hole",
            "[15]",  # ten or more of these in 15% of the books
            "{iv}",
            "By Charles Dickens",
            "Illustrated",
        ],
    )
    def test_furniture_is_dropped(self, unit: str) -> None:
        assert not is_prose(unit)

    @pytest.mark.parametrize(
        "unit",
        [
            "“Frequently.”",  # 98% of what a length-only rule deletes looks like this
            "“How often?”",
            "Alice sighed wearily.",
            "“But your client—”",
            "He laughed.",
        ],
    )
    def test_short_prose_is_kept(self, unit: str) -> None:
        assert is_prose(unit)

    def test_a_long_unit_is_kept_without_terminal_punctuation(self) -> None:
        assert is_prose("one two three four five six")

    def test_the_word_threshold_is_inclusive(self) -> None:
        assert is_prose("one two three four five", min_words=MIN_UNIT_WORDS)
        assert not is_prose("one two three four", min_words=MIN_UNIT_WORDS)

    def test_whitespace_is_not_prose(self) -> None:
        assert not is_prose("   ")


class TestUnspacedUnits:
    """The rule has to hold for a writing system that does not space its words.

    Without this, ``.split()`` returns one item for a whole paragraph, every unit
    of an all-Japanese book fails the length test, and the book is reduced to
    nothing without an exception anywhere.
    """

    @pytest.mark.parametrize(
        "unit",
        [
            "吾輩は猫である。名前はまだ無い。",
            "どこで生れたか頓と見当がつかぬ。",
            "「そうですか」",
            "彼は笑った。",
        ],
    )
    def test_japanese_prose_is_kept(self, unit: str) -> None:
        assert is_prose(unit)

    @pytest.mark.parametrize("unit", ["一", "十三", "×", "序"])
    def test_japanese_furniture_is_dropped(self, unit: str) -> None:
        assert not is_prose(unit)

    def test_a_long_japanese_unit_is_kept_without_terminal_punctuation(self) -> None:
        assert is_prose("どこで生れたか頓と見当がつかぬ")

    def test_the_full_width_full_stop_ends_a_unit(self) -> None:
        assert is_prose("そうか。")
        assert is_prose("そうか！")
        assert is_prose("そうか？")

    def test_a_closing_japanese_quote_ends_a_unit(self) -> None:
        assert is_prose("「あ」")
