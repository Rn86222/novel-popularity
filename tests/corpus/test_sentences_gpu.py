"""Checks against the real segmenter; needs a GPU (``rye run test -m gpu``)."""

import pytest

from novel_popularity.corpus.sentences import SaTSegmenter

pytestmark = pytest.mark.gpu

# Dialogue: sentences end after the closing quotation mark.
DIALOGUE = (
    "“I have no data yet,” he answered. “It is a capital mistake to "
    "theorise before one has data.” “Frequently.” “How often?” "
    "“Well, some hundreds of times.” He laughed. “Then you have an "
    "advantage of me,” said I."
)


@pytest.fixture(scope="module")
def segmenter() -> SaTSegmenter:
    return SaTSegmenter()


def test_dialogue_does_not_come_out_as_one_sentence(segmenter: SaTSegmenter) -> None:
    (spans,) = segmenter([DIALOGUE])
    assert len(spans) >= 6
    assert max(len(DIALOGUE[s:e].split()) for s, e in spans) <= 20


def test_an_abbreviation_does_not_end_a_sentence(segmenter: SaTSegmenter) -> None:
    text = "The astonishment was what he wished—that of Mrs. Bennet perhaps surpassing the rest."
    assert segmenter([text]) == [[(0, len(text))]]


def test_sentences_end_on_sentence_final_characters(segmenter: SaTSegmenter) -> None:
    (spans,) = segmenter([DIALOGUE])
    assert all(DIALOGUE[e - 1] in ".!?”" for _, e in spans)
