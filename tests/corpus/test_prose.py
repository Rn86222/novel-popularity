"""Placing paragraphs, sentences and chapters in the joined text."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from novel_popularity.corpus.prose import Chapter, Prose, Span, assemble


def one_sentence_each(paragraphs: Sequence[str]) -> list[list[Span]]:
    return [[(0, len(p))] for p in paragraphs]


def by_full_stop(paragraphs: Sequence[str]) -> list[list[Span]]:
    result = []
    for paragraph in paragraphs:
        spans, start = [], 0
        for index, character in enumerate(paragraph):
            if character == ".":
                spans.append((start, index + 1))
                start = index + 2
        result.append(spans)
    return result


CHAPTERS = [("CHAPTER I", ["He left.", "She stayed."]), ("CHAPTER II", ["He came back."])]


def test_paragraphs_are_joined_by_one_line_break() -> None:
    prose = assemble(CHAPTERS, one_sentence_each, source_chars=100)
    assert prose.text == "He left.\nShe stayed.\nHe came back."


def test_each_unit_span_holds_its_text() -> None:
    prose = assemble(CHAPTERS, by_full_stop, source_chars=100)
    assert [prose.text[s:e] for s, e in prose.paragraphs] == [
        "He left.",
        "She stayed.",
        "He came back.",
    ]
    assert [prose.text[c.start : c.end] for c in prose.chapters] == [
        "He left.\nShe stayed.",
        "He came back.",
    ]
    assert [c.title for c in prose.chapters] == ["CHAPTER I", "CHAPTER II"]


def test_sentence_spans_are_moved_from_paragraph_to_text_offsets() -> None:
    prose = assemble([("", ["A b. C d.", "E f."])], by_full_stop, source_chars=100)
    assert [prose.text[s:e] for s, e in prose.sentences] == ["A b.", "C d.", "E f."]


def test_a_chapter_without_paragraphs_leaves_no_span() -> None:
    prose = assemble([("I", []), ("II", ["Text."])], one_sentence_each, source_chars=10)
    assert prose.chapters == (Chapter(0, 5, "II"),)


def test_retention_is_the_share_of_source_characters_kept() -> None:
    assert assemble([("", ["abcde"])], one_sentence_each, source_chars=20).retention == 0.25


def test_overlapping_spans_are_refused() -> None:
    with pytest.raises(ValueError, match="overlaps"):
        Prose("abcdef", ((0, 4), (2, 6)), (), (), 6)
