"""Spans from segments; the segmenter itself is in test_sentences_gpu.py."""

from __future__ import annotations

from novel_popularity.corpus.sentences import spans_of, split_at_paragraphs


def test_spans_cover_each_segment_without_its_whitespace() -> None:
    text = "He left.  She stayed. "
    spans = spans_of(["He left.  ", "She stayed. "])
    assert [text[s:e] for s, e in spans] == ["He left.", "She stayed."]


def test_a_blank_segment_is_not_a_sentence() -> None:
    assert spans_of(["Yes.", "   "]) == [(0, 4)]


def test_leading_whitespace_is_outside_the_span() -> None:
    assert spans_of([" Yes."]) == [(1, 5)]


def test_spans_over_joined_paragraphs_are_cut_at_each_paragraph() -> None:
    paragraphs = ["A b. C d", "e. F."]
    # As over "A b. C d e. F.": the second sentence runs across the paragraph end.
    spans = [(0, 5), (5, 12), (12, 14)]
    result = split_at_paragraphs(spans, paragraphs)
    assert [[p[s:e] for s, e in local] for p, local in zip(paragraphs, result, strict=True)] == [
        ["A b.", "C d"],
        ["e.", "F."],
    ]


def test_a_paragraph_with_no_boundary_inside_is_one_sentence() -> None:
    assert split_at_paragraphs([(0, 2)], ["A.", "B."]) == [[(0, 2)], [(0, 2)]]
