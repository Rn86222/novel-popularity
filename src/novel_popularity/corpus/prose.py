"""Text ready to be scored, with its sentences, paragraphs and chapters as character spans."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

Span = tuple[int, int]
"""``[start, end)`` in :attr:`Prose.text`."""

PARAGRAPH_SEPARATOR = "\n"


@dataclass(frozen=True)
class Chapter:
    start: int
    end: int
    title: str
    """The heading as printed; it is not part of the scored text."""


@dataclass(frozen=True)
class Prose:
    text: str
    sentences: tuple[Span, ...]
    paragraphs: tuple[Span, ...]
    chapters: tuple[Chapter, ...]
    """Empty when the source marks no chapters."""
    source_chars: int
    """Characters of readable text in the source, for the share that was kept."""
    report: dict[str, object] = field(default_factory=dict)
    """What the preprocessing removed, for auditing a book."""

    def __post_init__(self) -> None:
        _check_spans("sentences", self.sentences, len(self.text))
        _check_spans("paragraphs", self.paragraphs, len(self.text))
        _check_spans("chapters", tuple((c.start, c.end) for c in self.chapters), len(self.text))

    @property
    def retention(self) -> float:
        return len(self.text) / self.source_chars if self.source_chars else 0.0


def _check_spans(name: str, spans: Sequence[Span], length: int) -> None:
    previous_end = 0
    for start, end in spans:
        if not previous_end <= start < end <= length:
            raise ValueError(f"{name} span ({start}, {end}) is empty, overlaps or exceeds the text")
        previous_end = end


SentenceSplitter = Callable[[Sequence[str]], list[list[Span]]]
"""Sentence spans within each paragraph, relative to that paragraph."""


def assemble(
    chapters: Sequence[tuple[str, Sequence[str]]],
    split_sentences: SentenceSplitter,
    *,
    source_chars: int,
    report: dict[str, object] | None = None,
) -> Prose:
    """Join paragraphs with :data:`PARAGRAPH_SEPARATOR` and place every unit in the joined text."""
    paragraph_texts = [paragraph for _, paragraphs in chapters for paragraph in paragraphs]
    sentence_spans = split_sentences(paragraph_texts) if paragraph_texts else []
    if len(sentence_spans) != len(paragraph_texts):
        raise ValueError("the sentence splitter must return one list per paragraph")

    pieces: list[str] = []
    paragraphs: list[Span] = []
    sentences: list[Span] = []
    chapter_spans: list[Chapter] = []
    cursor = 0
    index = 0
    for title, chapter_paragraphs in chapters:
        if not chapter_paragraphs:
            continue
        for paragraph in chapter_paragraphs:
            if pieces:
                pieces.append(PARAGRAPH_SEPARATOR)
                cursor += len(PARAGRAPH_SEPARATOR)
            start = cursor
            pieces.append(paragraph)
            cursor += len(paragraph)
            paragraphs.append((start, cursor))
            sentences.extend((start + s, start + e) for s, e in sentence_spans[index])
            index += 1
        chapter_spans.append(Chapter(paragraphs[-len(chapter_paragraphs)][0], cursor, title))

    return Prose(
        text="".join(pieces),
        sentences=tuple(sentences),
        paragraphs=tuple(paragraphs),
        chapters=tuple(chapter_spans),
        source_chars=source_chars,
        report=report or {},
    )
