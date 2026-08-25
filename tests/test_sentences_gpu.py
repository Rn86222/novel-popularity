"""Checks against the real segmenter.

Deselected by default (see ``addopts`` in pyproject.toml) because they download
weights and need a GPU. Run with ``rye run test -m gpu``.

The cases are the ones that decided the design: dialogue, which is where the
previous segmenter failed, and text whose line breaks say the opposite of what the
paragraph rule assumes.
"""

import pytest

from novel_popularity.corpus.sentences import SaTSegmenter, flatten, sentence_ends

pytestmark = pytest.mark.gpu

# Real dialogue. pysbd did not break after a closing quotation mark, so runs of
# dialogue came out as one segment: 3,324 words at the worst in Sherlock Holmes.
DIALOGUE = (
    "“I have no data yet,” he answered. “It is a capital mistake to "
    "theorise before one has data.” “Frequently.” “How often?” "
    "“Well, some hundreds of times.” He laughed. “Then you have an "
    "advantage of me,” said I."
)

# Wrapped in the shape 59.7% of this corpus uses: a blank line after every line,
# so the blank line is the wrap and the single newline is the paragraph break.
WRAPPED = (
    "cape the acquaintance now.”\r\n"
    "The astonishment of the ladies was just what he wished—that of Mrs.\r\n\r\n"
    "Bennet perhaps surpassing the rest; though when the first tumult of joy\r\n\r\n"
    "was over, she began to declare that it was what she had expected all the\r\n\r\n"
    "while.\r\n"
    "“How good it was in you, my dear Mr. Bennet!"
)


@pytest.fixture(scope="module")
def segmenter() -> SaTSegmenter:
    return SaTSegmenter()


def test_segments_reconstruct_the_input(segmenter: SaTSegmenter) -> None:
    assert "".join(segmenter.segment(DIALOGUE)) == DIALOGUE


def test_dialogue_does_not_come_out_as_one_segment(segmenter: SaTSegmenter) -> None:
    segments = segmenter.segment(DIALOGUE)
    assert len(segments) >= 6
    assert max(len(segment.split()) for segment in segments) <= 20


def test_a_wrap_inside_a_sentence_is_not_a_paragraph_break(segmenter: SaTSegmenter) -> None:
    # The case the blank-line rule and any punctuation rule both get wrong: the
    # period after "Mrs." looks like a sentence end and is not one.
    prose = segmenter.to_prose(WRAPPED)
    assert "that of Mrs. Bennet perhaps surpassing" in prose.text


def test_a_line_break_on_a_sentence_end_is_a_paragraph_break(segmenter: SaTSegmenter) -> None:
    prose = segmenter.to_prose(WRAPPED)
    assert prose.text.startswith("cape the acquaintance now.”\nThe astonishment")


def test_reported_sentence_ends_land_on_sentence_final_characters(
    segmenter: SaTSegmenter,
) -> None:
    prose = segmenter.to_prose(WRAPPED)
    assert prose.n_sentences >= 3
    assert all(prose.text[index] in ".!?”" for index in prose.sentence_ends)


def test_flattening_leaves_the_segmenter_no_line_breaks_to_follow(
    segmenter: SaTSegmenter,
) -> None:
    flattened = flatten(WRAPPED)
    assert "\n" not in flattened.text
    ends = sentence_ends(segmenter.segment(flattened.text))
    # The wrap after "Mrs." is a candidate break that must not be taken.
    wrap = flattened.text.index("that of Mrs.") + len("that of Mrs.")
    assert wrap in flattened.break_positions
    assert wrap - 1 not in ends
