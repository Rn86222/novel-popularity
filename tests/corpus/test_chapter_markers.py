"""Which lines name a chapter, on forms found in Gutenberg books."""

from __future__ import annotations

import pytest

from novel_popularity.corpus.chapter_markers import is_chapter_marker


@pytest.mark.parametrize(
    "text",
    [
        "CHAPTER IV",
        "Chapter Thirteen.",
        "Chapter Twenty One.",
        "CHAPTER THE SECOND.",
        "[p9] CHAPTER I",
        "XII.",
        "II “Neva to See You!”",
        "Story 1—Chapter I.",
        "Prologue",
    ],
)
def test_a_chapter_heading_is_recognised(text: str) -> None:
    assert is_chapter_marker(text)


@pytest.mark.parametrize(
    "text", ["LIL. By the Author of “Laddie.”", "1904", "CONTENTS", "The Snow Witch."]
)
def test_a_heading_that_is_not_a_chapter_is_refused(text: str) -> None:
    assert not is_chapter_marker(text)


@pytest.mark.parametrize("text", ["CHAPTER I.", "XIV."])
def test_a_paragraph_holding_only_a_chapter_number_is_recognised(text: str) -> None:
    assert is_chapter_marker(text, in_paragraph=True)


@pytest.mark.parametrize("text", ["One.", "I did not know.", "IV. The Spy"])
def test_a_paragraph_of_dialogue_or_prose_is_not_a_chapter(text: str) -> None:
    assert not is_chapter_marker(text, in_paragraph=True)
