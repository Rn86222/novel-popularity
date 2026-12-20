"""The narrative body of a Project Gutenberg HTML book, as chapters of paragraphs.

Rules and their grounds are in docs/pipeline.md.
"""

from __future__ import annotations

import dataclasses
import logging
import re
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from itertools import accumulate
from typing import Final, Protocol

from lxml import etree
from lxml import html as lxml_html
from lxml.html import HtmlElement

from .chapter_markers import (
    chapter_number,
    division,
    has_description,
    is_chapter_marker,
    numbers_plain_titles,
)
from .prose import Prose, Span, assemble
from .sentences import SaTSegmenter, segmentation_label

logger = logging.getLogger(__name__)

EXTRACTION_VERSION: Final = "html-body-v14"
"""Part of the preprocessing and corpus labels: bump it whenever a rule below changes the output."""

_HEADINGS: Final = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
_BLOCKS: Final = frozenset(
    {
        "p",
        "div",
        "blockquote",
        "li",
        "ul",
        "ol",
        "dl",
        "dd",
        "dt",
        "pre",
        "section",
        "article",
        "header",
        "footer",
        "main",
        "aside",
        "center",
        "address",
    }
)
_DROPPED_TAGS: Final = {
    "table": "table",
    "img": "illustration",
    "figure": "illustration",
    "figcaption": "illustration",
    "map": "illustration",
    "hr": "rule",
    "script": "markup",
    "style": "markup",
    "head": "markup",
    "title": "markup",
}
"""Elements dropped whole, and the kind of text they are counted as in ``removed_chars``."""

_NOISE_CLASS_PREFIXES: Final = {
    "page number": ("pagenum", "pageno", "page-num", "pgnum"),
    "illustration": ("fig", "illus", "img", "image", "caption"),
    "footnote": ("footnote", "fnanchor", "fn-", "fnote"),
    "transcriber's note": ("tnote", "transnote", "trans-note", "transcriber"),
    "table of contents": ("toc",),
    "title page": ("titlepage",),
    "sidenote": ("sidenote",),
}
"""Classes the Distributed Proofreaders and Gutenberg stylesheets give to non-narrative text."""

_LINKS: Final = frozenset({"a", "span"})
_TITLE_ID: Final = "pg-title-no-subtitle"
"""The Gutenberg header's span holding the title without its subtitle."""

_CONTENTS_LINK: Final = re.compile(
    r"^\W*(?:(?:back|return|go)\s+to\s+)?(?:the\s+)?(?:(?:table\s+of\s+)?contents|toc)\W*$",
    re.IGNORECASE,
)
"""A link back to the contents, which some files put inside every chapter heading."""

_FOOTNOTE_MARKER: Final = re.compile(r"^\s*\[?\s*(\d{1,3}|[A-Za-z*†‡§])\s*\]?\s*$")

_MATTER_HEADING: Final = re.compile(
    r"^(?:(?:table of )?contents|list of|illustrations|preface|foreword|introduction|"
    r"introductory|dedicat|acknowledg|(?:author'?s |editor'?s |translator'?s )?notes?\b|"
    r"foot-?notes|end-?notes|transcriber|glossary|index\b|appendix|bibliograph|errata|"
    r"advertisement|books by|works by|by the same author|uniform with|(?:the end|finis)\W*$|"
    r"colophon|publisher)",
    re.IGNORECASE,
)
"""A heading of front or back matter; ``The End of the Voyage`` is a chapter title."""
_END_OF_HEADING: Final = re.compile(r"^\W*(?:the\s+)?end\s+of\b", re.IGNORECASE)
_NOTES_HEADING: Final = re.compile(
    r"^(?:(?:author'?s |editor'?s |translator'?s )?notes?|foot-?notes|end-?notes|appendix|"
    r"glossary|index|errata|bibliograph)\b",
    re.IGNORECASE,
)
"""Back matter whose entries may be numbered like chapters: ``NOTES. / I. / II.``"""

_BYLINE: Final = re.compile(r"^(?i:by)\s+(?!(?i:the|a|an)\b)[A-Z]")
"""``By Jack London``, not the chapter title ``By a Ruse.``: another work begins."""


_NOTE_OPENING: Final = re.compile(
    r"([\[{])\s*(footnote|illustration|transcriber|sidenote)\b", re.IGNORECASE
)
_CLOSING: Final = {"[": "]", "{": "}"}
_NOTE_KINDS: Final = {
    "foot": "footnote",
    "illu": "illustration",
    "tran": "transcriber's note",
    "side": "footnote",
}
_EMPTY_BRACKETS: Final = re.compile(r"\[\s*\]")
"""What a footnote anchor leaves behind when it was ``[<a>1</a>]``."""

_THE_END: Final = re.compile(r"^\W*(?:the\s+end|finis)\W*$", re.IGNORECASE)
"""``THE END``, ``[The End]``: the work has ended."""
_END_OF: Final = re.compile(
    r"^\[?(?:the\s+)?end\s+of\s+(?!(?:the\s+)?(?:\w+\s+)?(?:volume|vol|book|part|chapter|letter|"
    r"day|act|canto|section|series)\b)(?:[^\"\u201c\u201d\s]+\s+){0,9}[^\"\u201c\u201d\s]+\s*\]?$",
    re.IGNORECASE,
)
"""``End of THE MONASTERY.`` ends the work; ``END OF VOLUME IV.`` or ``The End of the First
Letter.`` ends a division within it."""
_END_OF_SHARE: Final = 0.1
"""Unlike ``THE END``, ``End of ...`` titles a division often enough to need little after it."""
_AFTERWORD: Final = re.compile(
    r"^\W*transcriber|\bpage\b.*\bchanged\s+to\b", re.IGNORECASE | re.DOTALL
)
"""A transcriber's note or an erratum list: nothing after it is the work."""
_IMPRINT: Final = re.compile(
    r"(?i:\bprinted\s+by\b|\bprinted\s+in\s+(?:the\s+)?(?:great\s+britain|england|scotland|u\.?\s*s\.?\s*a|united\s+state|canada|germany|bavaria)|\bpublishers?\b|\bprinters?\b|\bu\s*\.\s*s\s*\.\s*a\b)"
    r"|\b[A-Z][\w']+\s+(?:Press|PRESS)\b"
    r"|\b[A-Z][\w.'&]*,?\s+(?:Company|Co\.|Limited|Ltd|COMPANY|CO\.|LIMITED|LTD)\b"
)
"""``Printed by Cassell & Company``, ``THE GRESHAM PRESS``; not a sentence about the press."""
_MAX_IMPRINT_WORDS: Final = 25
_TAIL_SHARE: Final = 0.25
"""Back matter follows the work: an end marker earlier than this is a division within it."""
_NAVIGATION: Final = re.compile(r"^(?:\s*\|[^|]*\|){3,}\s*$")
"""``| Chapter 1 | | Chapter 2 | ...``: links back to the chapters, rendered as text."""
_LISTING: Final = re.compile(
    r"\bprice\b|\b\d+(?:mo|vo)\b|\b(?:cloth|boards|postpaid|post-paid)\b|\$\s?\d|"
    r"\b\d+s\.\s?(?:\d+d\.)?|\bprinted by\b|\bpublishers?\b|"
    r"(?-i:\.\s+[Bb]y\s+(?:[A-Z][\w.\'-]*\s*){1,4}\.?$)",
    re.IGNORECASE,
)
"""Prices, formats, imprints and ``Title. By Author.``: the vocabulary of a book list."""
_MIN_LISTINGS: Final = 3
_LISTING_SHARE: Final = 0.2
_LISTING_WINDOW: Final = 6
"""A catalogue starts where listings come close together, not at a stray ``price``."""
_MIN_UNIT_WORDS: Final = 5
"""Short lines just before a catalogue (``LONDON:``) go with it."""


@dataclass(frozen=True)
class Heading:
    level: int
    text: str
    contained: bool = False
    """The first heading of an element of class ``chapter``."""
    title_page: bool = False
    """A line of a ``class="titlepage"`` element: a title or a boundary, never a chapter's number
    (a catalogue's ``PART FIRST`` would make it the last chapter, Kiana, 60066)."""

    @property
    def names_chapter(self) -> bool:
        return not self.title_page


@dataclass
class Section:
    """One or more consecutive headings and the paragraphs up to the next heading."""

    headings: list[Heading]
    paragraphs: list[str] = field(default_factory=list)
    is_chapter: bool = False
    """Set by :func:`_mark_chapters`, which checks numbering across sections."""
    is_title: bool = False
    """Opened by a heading that repeats the book's title, where the work itself begins."""
    plain_one: bool = True
    """Whether ``I THE START`` names chapter I in this book; see ``numbers_plain_titles``."""
    by_container: bool = False
    """Whether this book's chapters are its ``class="chapter"`` elements; see ``_raw_sections``."""
    under_matter: bool = False
    """Numbered like a chapter, but a part of the notes or introduction above it."""

    @property
    def marker(self) -> str | None:
        """The first heading that names a chapter, if any."""
        named = next(
            (
                h.text
                for h in self.headings
                if h.names_chapter and is_chapter_marker(h.text, plain_one=self.plain_one)
            ),
            None,
        )
        if named is not None or not self.by_container or self.is_title:
            return named
        return next((h.text for h in self.headings if _opens_container_chapter(h)), None)

    @property
    def named_marker(self) -> str | None:
        """The marker if its text names a chapter; not a title taken from a chapter element."""
        marker = self.marker
        if marker is None or not is_chapter_marker(marker, plain_one=self.plain_one):
            return None
        return marker

    @property
    def number(self) -> int | None:
        return None if self.named_marker is None else chapter_number(self.named_marker)

    @property
    def division(self) -> str | None:
        """``chapter``, ``book``, ``story``; not read from a title like ``STORY OF THE DOOR``."""
        return None if self.named_marker is None else division(self.named_marker)

    @property
    def opens_nothing(self) -> bool:
        """Headings that name no new work: the book's own title, ``The End of ...``."""
        return self.is_title or all(_END_OF_HEADING.match(h.text) for h in self.headings)

    @property
    def is_byline(self) -> bool:
        return any(_BYLINE.match(h.text) for h in self.headings)

    @property
    def title(self) -> str:
        return " / ".join(h.text for h in self.headings)

    @property
    def level(self) -> int:
        return min((h.level for h in self.headings), default=7)

    @property
    def is_matter(self) -> bool:
        """Front or back matter, unless a heading also names a chapter."""
        return (
            self.marker is None
            and not self.is_title
            and any(_MATTER_HEADING.match(h.text) for h in self.headings)
        )


@dataclass(frozen=True)
class ChapterMarker:
    text: str
    number: int | None
    division: str | None
    """``chapter``, ``book``, ``story`` and so on; None for a bare number."""
    titled: bool
    """A heading that names no chapter (a work's title) came between the last text and it."""
    within: str | None = None
    """The kind of the marker just before it, if of another kind: ``CHAPTER I`` under ``BOOK II``
    or under a part numbered ``II``."""

    @property
    def kind(self) -> str:
        return self.division or "number"


@dataclass(frozen=True)
class Extraction:
    """The body, or why there is none, and what was removed on the way."""

    chapters: tuple[tuple[str, tuple[str, ...]], ...]
    source_chars: int
    """Readable characters between the Gutenberg header and footer, before any rule here."""
    removed_chars: dict[str, int]
    dropped_sections: tuple[str, ...]
    failure: str | None = None
    markers: tuple[ChapterMarker, ...] = ()
    """Each kept chapter's marker, in order."""
    bylines_in_body: int = 0
    """Distinct authors named by headings such as ``By Jack London`` within the body."""
    chaptered: bool = True
    """False when no heading names a chapter: the body is then one undivided run of text."""
    dropped_prose_words: int = 0
    """Words of prose left out under headings that are not front or back matter: another work
    in the file, or part of this one the rules did not recognise."""

    @property
    def restarts_under_new_title(self) -> int:
        """New works begun inside the body: ``STORY 2``, or numbering begun again at 1 under a
        new title within one kind of marker.

        A novel restarts its chapters under a division of another kind (``BOOK II``, a part
        numbered ``II``); a volume of separate works restarts them under each work's title.
        """
        restarts = sum(
            1
            for marker in self.markers[1:]
            if marker.number == 1 and marker.titled and marker.within is None
        )
        # A STORY heading with no text of its own shows as the chapter recorded within it;
        # the first story may begin before the body does.
        stories = sum(
            1 for marker in self.markers[1:] if "story" in (marker.division, marker.within)
        )
        return restarts + stories


def extract_body(document: str) -> Extraction:
    """Chapters of paragraphs from a Gutenberg ``pg<id>-images.html`` file."""
    body, book_title = _parse(document)
    source_chars = len(_collapse(body.text_content()))
    removed = Counter[str]()
    _restore_drop_capitals(body)
    _drop_noise(body, removed)

    sections = list(_sections(body, book_title))
    every_section = list(sections)
    _mark_chapters(sections)
    first = _first_chapter(sections)
    chaptered = first is not None
    if first is None:
        undivided = _undivided_work(sections)
        if undivided is None:
            return Extraction(
                (),
                source_chars,
                dict(removed),
                tuple(s.title for s in sections),
                failure="no prose",
            )
        sections, dropped = undivided
        first = 0
    else:
        if sections[first].number == _UNMARKED_FIRST + 1:
            first = _unmarked_first_chapter(sections, first)
        elif sections[first].by_container:
            first = _prose_before(sections, first)

        dropped = [s.title for s in sections[:first]]
    last = max((i for i, s in enumerate(sections) if s.is_chapter), default=first)
    kept: list[Section] = []
    for index in range(first, len(sections)):
        section = sections[index]
        if index > last and (section.is_matter or (chaptered and section.is_byline)):
            dropped.extend(s.title for s in sections[index:])
            break
        if section.is_matter:
            dropped.append(section.title)
        else:
            kept.append(section)

    chapters: list[tuple[str, list[str]]] = []
    markers: list[ChapterMarker] = []
    titled = False
    for section in kept:
        if (chaptered and section.is_chapter) or not chapters:
            chapters.append((section.title if chaptered else "", []))
            kind = section.division or "number"
            previous = markers[-1].kind if markers else None
            within = previous if previous is not None and previous != kind else None
            markers.append(
                ChapterMarker(
                    section.marker or section.title,
                    section.number,
                    section.division,
                    titled,
                    within,
                )
            )
            titled = False
        elif section.headings and not section.paragraphs and not section.opens_nothing:
            titled = True
        if section.paragraphs:
            titled = False
        chapters[-1][1].extend(_strip_notes(section.paragraphs, removed))
    if chapters:
        title, paragraphs = chapters[-1]
        chapters[-1] = (title, _cut_trailing_matter(paragraphs, removed, chaptered=chaptered))

    nonempty = [i for i, (_, paragraphs) in enumerate(chapters) if paragraphs]
    kept_ids = {id(s) for s in kept}
    return Extraction(
        chapters=tuple((chapters[i][0], tuple(chapters[i][1])) for i in nonempty),
        source_chars=source_chars,
        removed_chars=dict(removed),
        dropped_sections=tuple(dropped),
        markers=tuple(markers[i] for i in nonempty) if chaptered else (),
        bylines_in_body=len(
            {_name_key(h.text) for s in kept for h in s.headings if _BYLINE.match(h.text)}
        ),
        chaptered=chaptered,
        dropped_prose_words=sum(
            len(p.split())
            for s in every_section
            if id(s) not in kept_ids and not (s.is_matter or s.under_matter)
            for p in s.paragraphs
            if len(p.split()) >= _MIN_OPENING_WORDS
        ),
    )


_UNMARKED_FIRST: Final = 1
"""Many stories open chapter I straight after the title and number from II."""
_MAX_SKIPPED_NUMBERS: Final = 1
"""A bare number may skip one chapter, as Chapter Captor's missing-chapter search allows."""


_MIN_OPENING_WORDS: Final = 40
"""Title pages and imprints are short lines; a work opens with a paragraph of prose."""


def _first_chapter(sections: list[Section]) -> int | None:
    """The chapter the body starts at: the first with text that can begin a numbered run.

    A contents list written as chapter headings has no text under each entry, and a
    sequel's teaser (``Chapter XXXII``) or a series number (``Book VI``) cannot begin one.
    """
    if not any(s.is_chapter and s.division not in _NARRATIVE for s in sections):
        return None  # A prologue or epilogue alone does not divide a work into chapters.
    numbers = [s.number for s in sections]
    contents = _contents_entries(sections, numbers)
    with_text = [
        i for i, s in enumerate(sections) if s.is_chapter and s.paragraphs and i not in contents
    ]
    for index in with_text:
        number = numbers[index]
        if number is None or number <= _UNMARKED_FIRST + 1:
            return index
    return with_text[0] if with_text else None


def _contents_entries(sections: list[Section], numbers: list[int | None]) -> set[int]:
    """Runs of short entries whose chapters all come again further on, many times longer:
    a contents list laid out as headings and text (The Power and the Glory, 10068).

    ``PART I`` and ``PART II`` over their titles, with chapters ``I`` and ``II`` under them, are
    not a list (Delusion and Dream, 44917).
    """
    chapters = [i for i, s in enumerate(sections) if s.is_chapter]
    # A chapter runs to the next one: Possessed (22152) puts only "Top" under each CHAPTER
    # heading and the text under the title heading after it.
    ends = [*chapters[1:], len(sections)]
    words = {
        i: sum(len(p.split()) for s in sections[i:end] for p in s.paragraphs)
        for i, end in zip(chapters, ends, strict=True)
    }
    # The longest chapter after each position for each number, gathered from the end.
    longest_later: dict[int, int] = {}
    listed: dict[int, bool] = {}
    for i in reversed(chapters):
        number = numbers[i]
        listed[i] = (
            number is not None
            and 0 < words[i] < _MAX_ENTRY_WORDS
            and longest_later.get(number, 0) >= _ENTRY_RATIO * words[i]
        )
        if number is not None:
            longest_later[number] = max(longest_later.get(number, 0), words[i])
    entries: set[int] = set()
    run: list[int] = []
    for i in chapters:
        if listed[i]:
            run.append(i)
            continue
        if len(run) >= _MIN_CONTENTS_ENTRIES:
            entries.update(run)
        run = []
    if len(run) >= _MIN_CONTENTS_ENTRIES:
        entries.update(run)
    return entries


_MIN_CONTENTS_ENTRIES: Final = 3


_MAX_ENTRY_WORDS: Final = 200
_ENTRY_RATIO: Final = 5
"""A contents entry may carry a synopsis (Mr. Durant of Salt Lake City, 56685), but its chapter
is several times longer."""


def _undivided_work(sections: list[Section]) -> tuple[list[Section], list[str]] | None:
    """The sections of a work with no chapters, from its opening prose, and the titles dropped."""
    run = _largest_run(sections)
    opening = None if run is None else _opening_section(sections, *run)
    if run is None or opening is None:
        return None
    sections[opening].paragraphs = _from_opening(sections[opening].paragraphs)
    dropped = [s.title for s in sections[:opening]] + [s.title for s in sections[run[1] :]]
    return sections[opening : run[1]], dropped


def _largest_run(sections: list[Section]) -> tuple[int, int] | None:
    """``[start, end)`` of the run of sections between matter headings with the most words.

    An undivided work is its book's largest stretch of text; front and back matter
    headings bound it, while letter or scene headings inside it do not.
    """
    best: tuple[int, int] | None = None
    best_words = 0
    start = 0
    for end in [*(i for i, s in enumerate(sections) if s.is_matter), len(sections)]:
        words = sum(len(p.split()) for s in sections[start:end] for p in s.paragraphs)
        if words > best_words:
            best, best_words = (start, end), words
        start = end + 1
    return best


def _opening_section(sections: list[Section], start: int, end: int) -> int | None:
    """The first section of the run that holds a paragraph of prose."""
    for index in range(start, end):
        if any(len(p.split()) >= _MIN_OPENING_WORDS for p in sections[index].paragraphs):
            return index
    return None


_SENTENCE_END: Final = re.compile(r"[.!?\u2026][\"'\u201d\u2019)\]]*$|[\"'\u201d\u2019]$")


def _from_opening(paragraphs: list[str]) -> list[str]:
    """Drop title-page lines before the first paragraph of prose.

    Lines just before it that read as sentences (``"Hi!"``) are part of the work.
    """
    start = next(i for i, p in enumerate(paragraphs) if len(p.split()) >= _MIN_OPENING_WORDS)
    while start > 0:
        line = paragraphs[start - 1].strip()
        if not (_SENTENCE_END.search(line) and any(ch.islower() for ch in line)):
            break
        start -= 1
    return paragraphs[start:]


def _unmarked_first_chapter(sections: list[Section], second: int) -> int:
    """The section holding chapter I when the numbering starts at II, made a chapter."""
    for index in range(second - 1, -1, -1):
        section = sections[index]
        if section.is_matter:
            break
        if section.paragraphs:
            section.is_chapter = True
            return index
    return second


def _prose_before(sections: list[Section], first: int) -> int:
    """The earliest section of prose above the first chapter element, below any matter heading.

    Not every file puts its opening in a ``class="chapter"`` element: The Castlecourt Diamond
    Mystery (64934) leaves its first statement out of one.
    """
    start = first
    for index in range(first - 1, -1, -1):
        section = sections[index]
        if section.is_matter:
            break
        if any(len(p.split()) >= _MIN_OPENING_WORDS for p in section.paragraphs):
            start = index
    if start != first:
        sections[start].paragraphs = _from_opening(sections[start].paragraphs)
        sections[start].is_chapter = True
    return start


def _mark_chapters(sections: list[Section]) -> None:
    """Accept a bare-number marker only where it starts or continues a numbered run.

    ``CHAPTER IV`` names its division and is always accepted; ``L. FRANK BAUM``,
    ``522 Broadway.`` and ``Seventh Thousand.`` fit no run and are not chapters, nor are
    numbered entries under ``NOTES`` after the text has begun.
    """
    previous: int | None = None
    began = in_notes = after_division = False
    # A lone ``I`` with no other marker is a line of the text: ``I.`` in The Purple Cloud. A lone
    # ``II`` follows an unmarked first part.
    markers = [s.marker for s in sections if s.marker is not None]
    lone = len(markers) < _MIN_CHAPTERS
    for section in sections:
        marker = section.marker
        if marker is None:
            in_notes = in_notes or (
                began and section.is_matter and bool(_NOTES_HEADING.match(section.title))
            )
            continue
        number = section.number
        described = section.named_marker is not None and has_description(marker)
        fits = described or (
            not in_notes
            and not (lone and number == 1)
            and (
                number is None
                or number == 1
                or ((previous is None or after_division) and number == _UNMARKED_FIRST + 1)
                or (
                    previous is not None
                    and previous < number <= previous + 1 + _MAX_SKIPPED_NUMBERS
                )
            )
        )
        section.under_matter = in_notes and not fits
        if fits:
            section.is_chapter = True
            began = began or bool(section.paragraphs)
            in_notes = in_notes and not described
            after_division = section.division in _ABOVE_CHAPTER
            if number is not None and not after_division:
                previous = number


_ABOVE_CHAPTER: Final = frozenset({"book", "part", "volume"})
_NARRATIVE: Final = frozenset({"prologue", "epilogue", "proem", "prelude"})
"""Divisions whose numbers run apart from their chapters': ``BOOK II`` then ``VII``, or ``II``
when the division's heading opens chapter I."""


def _name_key(byline: str) -> str:
    """``By JACK LONDON.`` and ``by Jack London`` name the same author."""
    return re.sub(r"[^a-z]+", " ", byline.lower()).removeprefix("by ").strip()


def _tidy_lines(text: str) -> str:
    return "\n".join(" ".join(line.split()) for line in text.split("\n") if line.strip())


def _strip_notes(paragraphs: list[str], removed: Counter[str]) -> list[str]:
    """Remove bracketed notes typed into the text, which may run over several paragraphs.

    A note whose bracket is never closed is left in place rather than taking the rest with it.
    """
    text = _PARAGRAPH_BREAK.join(paragraphs)
    pieces: list[str] = []
    cursor = 0
    for opening in _NOTE_OPENING.finditer(text):
        if opening.start() < cursor:
            continue
        close = _closing_bracket(text, opening.end(), opening.group(1))
        if close is None:
            continue
        note = text[opening.start() : close + 1]
        breaks = note.count(_PARAGRAPH_BREAK)
        removed[_NOTE_KINDS[opening.group(2).lower()[:4]]] += len(note) - breaks
        pieces.append(text[cursor : opening.start()] + _PARAGRAPH_BREAK * breaks)
        cursor = close + 1
    pieces.append(text[cursor:])
    kept: list[str] = []
    for paragraph in "".join(pieces).split(_PARAGRAPH_BREAK):
        tidy = _tidy_lines(_EMPTY_BRACKETS.sub("", paragraph))
        if _NAVIGATION.match(tidy):
            removed["navigation"] += len(tidy)
        elif any(ch.isalnum() for ch in tidy):
            kept.append(tidy)
    return kept


_PARAGRAPH_BREAK: Final = "\x00"


def _closing_bracket(text: str, start: int, opener: str) -> int | None:
    """Where the bracket opened just before ``start`` closes, if it does."""
    depth = 1
    closer = _CLOSING[opener]
    for index in range(start, len(text)):
        depth += {opener: 1, closer: -1}.get(text[index], 0)
        if depth == 0:
            return index
    return None


def _is_label(line: str) -> bool:
    """A short line that does not read as a sentence: ``LONDON:``, not ``And we did.``"""
    stripped = line.strip()
    reads_as_sentence = bool(_SENTENCE_END.search(stripped)) and any(
        ch.islower() for ch in stripped
    )
    return len(stripped.split()) < _MIN_UNIT_WORDS and not reads_as_sentence


def _cut_trailing_matter(
    paragraphs: list[str], removed: Counter[str], *, chaptered: bool
) -> list[str]:
    """End the last chapter where the work ends and back matter that has no heading begins.

    At ``THE END`` anywhere in a chaptered book's last chapter, where a long catalogue can
    follow; otherwise at ``THE END``, a transcriber's note or an erratum in the chapter's last
    quarter (an undivided work is one chapter, so a note at its head or ``End of the First
    Day`` inside it must not end it); at a run of publisher's listings; then imprint lines.
    """
    starts = list(accumulate((len(p) for p in paragraphs), initial=0))
    total = starts.pop()
    late = [start >= (1 - _TAIL_SHARE) * total for start in starts]
    early_notes = {i for i, p in enumerate(paragraphs) if not late[i] and _AFTERWORD.search(p)}
    end = next(
        (
            i
            for i, p in enumerate(paragraphs)
            if late[i]
            and (
                _THE_END.match(p)
                or _AFTERWORD.search(p)
                or (_END_OF.match(p) and total - starts[i] - len(p) <= _END_OF_SHARE * total)
            )
        ),
        len(paragraphs),
    )
    # Not the chapter's first paragraph: a last chapter can be titled "The End".
    last_end = max((i for i, p in enumerate(paragraphs) if i and _THE_END.match(p)), default=end)
    if chaptered:
        end = min(end, last_end)
    at_the_end = end < len(paragraphs) and bool(_THE_END.match(paragraphs[end]))
    removed["transcriber's note"] += sum(len(paragraphs[i]) for i in early_notes)
    paragraphs = [p for i, p in enumerate(paragraphs) if i not in early_notes]
    end -= sum(1 for i in early_notes if i < end)
    # After THE END there is nothing left to search; before it, listings are the story's.
    listing = [] if at_the_end else [bool(_LISTING.search(p)) for p in paragraphs[:end]]
    listings_from = list(accumulate(reversed(listing), initial=0))[::-1]
    for start in (i for i, is_listing in enumerate(listing) if is_listing):
        dense = sum(listing[start : start + _LISTING_WINDOW]) >= _MIN_LISTINGS
        if dense and listings_from[start] >= _LISTING_SHARE * (len(listing) - start):
            end = start
            while end > 0 and _is_label(paragraphs[end - 1]):
                end -= 1
            break
    while (
        end > 0
        and (_IMPRINT.search(paragraphs[end - 1]) or _BYLINE.match(paragraphs[end - 1]))
        and len(paragraphs[end - 1].split()) < _MAX_IMPRINT_WORDS
    ):
        end -= 1
    removed["trailing matter"] += sum(len(p) for p in paragraphs[end:])
    return paragraphs[:end]


def _parse(document: str) -> tuple[HtmlElement, str]:
    """The ``<body>`` without Gutenberg's header, footer and licence, and the book's title."""
    root = lxml_html.document_fromstring(document)
    if not isinstance(root, HtmlElement):
        raise TypeError(f"lxml parsed the document as {type(root).__name__}, not HTML")
    body = root.body
    title = next(
        (" ".join(e.text_content().split()) for e in body.iter() if e.get("id") == _TITLE_ID), ""
    )
    boilerplate = [
        element
        for element in body.iter()
        if isinstance(element.tag, str)
        and (
            element.get("id") in ("pg-header", "pg-footer")
            or "pg-boilerplate" in (element.get("class") or "").split()
        )
    ]
    for element in boilerplate:
        if element.getparent() is not None:
            element.drop_tree()
    return body, title


def _restore_drop_capitals(body: HtmlElement) -> None:
    """Put back the first letter of a paragraph that an image shows as a drop capital.

    ``<img alt="T">`` followed by ``here was once`` reads ``There was once``, and followed
    directly by ``R. BENNET`` reads ``MR. BENNET``; the image itself is then dropped as an
    illustration.
    """
    for image in body.iter("img"):
        letter = (image.get("alt") or "").strip()
        if len(letter) != 1 or not letter.isalpha():
            continue
        following = image.xpath("following::text()[normalize-space()][1]")
        if not following:
            continue
        text = following[0]
        # lxml returns text nodes as str subclasses that know their element.
        if not isinstance(text, etree._ElementUnicodeResult) or not _continues_word(text):
            continue
        holder = text.getparent()
        if holder is None:
            continue
        restored = letter + text.lstrip()
        if text.is_tail:
            holder.tail = restored
        else:
            holder.text = restored


_CAPITALS_RUN: Final = re.compile(r"[A-Z]+\b")


def _continues_word(text: str) -> bool:
    """``here was once`` after a drop capital, or ``R. BENNET`` set right against it."""
    stripped = text.lstrip()
    if stripped[:1].islower():
        return True
    return text[:1].isupper() and bool(_CAPITALS_RUN.match(text))


def _drop_noise(body: HtmlElement, removed: Counter[str]) -> None:
    for element in list(body.iter()):
        if not isinstance(element.tag, str) or element.getparent() is None:
            continue
        kind = _noise_kind(element)
        if kind is None:
            continue
        if kind in _WRAPPING_KINDS and _wraps_prose(element):
            _unwrap(element)
            continue
        if kind in _HEADING_KINDS and element.tag not in _LINKS:
            _make_headings(element)
            continue
        if kind == "illustration" and element.tag not in _DROPPED_TAGS:
            # A chapter heading can sit inside an illustration's <div class="figcenter">.
            headings = [e for e in element.iterdescendants() if e.tag in _HEADINGS]
            for heading in [h for h in headings if is_chapter_marker(h.text_content())]:
                heading.tail = None
                element.addprevious(heading)
        removed[kind] += len(_collapse(element.text_content()))
        element.drop_tree()


_WRAPPING_KINDS: Final = frozenset({"table", "illustration", "title page", "sidenote"})
_HEADING_KINDS: Final = frozenset({"title page"})
"""Lines that are not text but still mark where things begin and end: a magazine's teaser, a
title page, ``<p class="titlepage">THE END</p>``, a part's title. A sidenote is dropped instead:
as a heading inside a chapter, a letter's address would divide it (The Day of His Youth, 33259)."""


def _make_headings(element: HtmlElement) -> None:
    """Read each paragraph of the element as a heading, which is not part of the text."""
    blocks = [e for e in element.iter() if e.tag in _BLOCKS and e.tag != "div"] or [element]
    for block in blocks:
        text = _collapse(block.text_content())
        # THE END stays a line of the last chapter, where it cuts off what follows (Kiana, 60066).
        if block.tag not in _HEADINGS and not (_THE_END.match(text) or _END_OF.match(text)):
            block.tag = _NOTE_HEADING
            block.set(_TITLE_PAGE_ATTRIBUTE, "1")
    if element.tag not in _HEADINGS and element.tag != _NOTE_HEADING:
        element.tag = "div"


_NOTE_HEADING: Final = "h6"
_TITLE_PAGE: Final = "title-page heading"
_TITLE_PAGE_ATTRIBUTE: Final = "data-title-page"
_MIN_WRAPPED_WORDS: Final = 300
"""More than any caption or title page: the element holds the text itself."""
_CELLS: Final = frozenset({"td", "th"})
_TABLE_PARTS: Final = frozenset({"table", "thead", "tbody", "tfoot", "tr", "col", "colgroup"})


def _wraps_prose(element: HtmlElement) -> bool:
    """Whether a table or figure element holds the text itself.

    Old files lay out a whole book, headings and all, in one table; an unclosed
    ``<div class="figcenter">`` holds the chapters after it.
    """
    if element.tag in _DROPPED_TAGS and element.tag != "table":
        return False
    if element.tag != "table":
        return len(element.text_content().split()) >= _MIN_WRAPPED_WORDS
    # A poem or letter set in a table has no headings; a contents table has short cells.
    return any(e.tag in _HEADINGS for e in element.iter()) and any(
        len(c.text_content().split()) >= _MIN_WRAPPED_WORDS for c in element.iter(*_CELLS)
    )


def _unwrap(element: HtmlElement) -> None:
    """Keep the element's text; a table's cells become blocks and its other parts go."""
    if element.tag != "table":
        return
    # A table nested in the layout, such as the contents, is left to be dropped on its own.
    own = [p for p in element.iter() if next(p.iterancestors("table"), element) is element]
    for part in own:
        if part.tag in _CELLS:
            part.tag = "div"
            part.attrib.clear()
        elif part.tag in _TABLE_PARTS and part.tag != "table":
            part.drop_tag()
    element.tag = "div"
    element.attrib.clear()


def _noise_kind(element: HtmlElement) -> str | None:
    tag = element.tag
    if tag in _DROPPED_TAGS:
        return _DROPPED_TAGS[tag]
    classes = (element.get("class") or "").lower().split()
    for kind, prefixes in _NOISE_CLASS_PREFIXES.items():
        if kind == "table of contents" and tag in _LINKS:
            # docutils wraps each chapter heading's text in <a class="toc-backref">.
            continue
        if any(c.startswith(prefixes) for c in classes):
            return kind
    if tag == "a" and _CONTENTS_LINK.match(element.text_content()):
        return "navigation"
    if tag in ("a", "sup") and _FOOTNOTE_MARKER.match(element.text_content()):
        href = element.get("href") or "".join(a.get("href") or "" for a in element.iter("a"))
        if href.startswith("#") and not _is_heading_text(element):
            return "footnote"
    return None


def _is_heading_text(element: HtmlElement) -> bool:
    """Whether ``element`` holds all of its heading's text: ``<h2><a href="#c1">I</a>.</h2>``."""
    heading = next((a for a in element.iterancestors() if a.tag in _HEADINGS), None)
    if heading is None:
        return False
    rest = heading.text_content().replace(element.text_content(), "", 1)
    return not any(ch.isalnum() for ch in rest)


def _opens_container_chapter(heading: Heading) -> bool:
    return heading.contained and not _MATTER_HEADING.match(heading.text)


_LIST_HEADING: Final = re.compile(
    r"^(?:(?:table of )?contents|list of|illustrations)\b", re.IGNORECASE
)
"""Matter that is a list of short lines, unlike a preface."""


def _sections(body: HtmlElement, book_title: str) -> Iterator[Section]:
    for section in _raw_sections(body, _title_key(book_title)):
        yield from _end_lists_at_prose(section)


def _title_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _end_lists_at_prose(section: Section) -> Iterator[Section]:
    """Split prose off a contents or illustrations section whose list was a dropped table."""
    is_list = bool(section.headings) and bool(_LIST_HEADING.match(section.headings[0].text))
    has_prose = any(len(p.split()) >= _MIN_OPENING_WORDS for p in section.paragraphs)
    if not (is_list and has_prose):
        yield section
        return
    prose = _from_opening(section.paragraphs)
    cut = len(section.paragraphs) - len(prose)
    yield dataclasses.replace(section, paragraphs=section.paragraphs[:cut])
    yield dataclasses.replace(section, headings=[], paragraphs=prose, is_title=False)


_FRONT_MATTER: Final = re.compile(
    r"^\W*(?:transcriber|acknowledg|preface|foreword|introduct|dedicat|"
    r"(?:author'?s |editor'?s |translator'?s )notes?\b)",
    re.IGNORECASE,
)
"""Matter that stands before a work and can end with its element; ``THE END`` and a catalogue
after it cannot, or the catalogue would be left as text."""


def _is_front_matter(section: Section) -> bool:
    return any(_FRONT_MATTER.match(h.text) for h in section.headings)


_MIN_CHAPTERS: Final = 2
"""One heading does not divide a work."""


def _raw_sections(body: HtmlElement, title_key: str) -> Iterator[Section]:
    _mark_container_headings(body)
    blocks = list(_blocks(body))
    headings = [(kind, text) for kind, _, text in blocks if kind in ("heading", _CONTAINED)]
    # Title-page lines name no chapter; they are left out of the count of named chapters.
    plain_one = any(numbers_plain_titles(text) for _, text in headings)
    # Where no two headings name a chapter, the markup's own chapter elements divide the work.
    named = sum(1 for _, text in headings if is_chapter_marker(text, plain_one=plain_one))
    contained = sum(
        1
        for kind, text in headings
        if kind == _CONTAINED and _opens_container_chapter(Heading(0, text, contained=True))
    )
    by_container = named < _MIN_CHAPTERS <= contained

    def new_section() -> Section:
        return Section(headings=[], plain_one=plain_one, by_container=by_container)

    current = new_section()
    for kind, level, text in blocks:
        if kind == _CLOSE:
            # Front matter in its own element ends with it: a transcriber's note in a <div>
            # followed by a story with no heading of its own.
            if current.is_matter and current.paragraphs and _is_front_matter(current):
                yield current
                current = new_section()
            continue
        if kind != "paragraph":
            heading = Heading(
                level, text, contained=kind == _CONTAINED, title_page=kind == _TITLE_PAGE
            )
            # A chapter, matter or title heading opens its own section even with no text since
            # the last heading: the contents list is often a table, which is dropped as noise,
            # and a dedication can sit right above the work's repeated title.
            # A title or matter-like heading right under a chapter marker is that chapter's title.
            under_marker = current.marker is not None and not current.paragraphs
            is_title = _repeats_title(text, title_key) and not under_marker
            matter = _MATTER_HEADING.match(text) and not under_marker
            opens = (
                (heading.names_chapter and is_chapter_marker(text, plain_one=plain_one))
                or matter
                or is_title
                or (by_container and _opens_container_chapter(heading))
            )
            if current.paragraphs or (opens and current.headings):
                yield current
                current = new_section()
            current.is_title = current.is_title or is_title
            current.headings.append(heading)
        else:
            current.paragraphs.append(text)
    yield current


_MIN_TITLE_KEY: Final = 8


def _repeats_title(heading: str, title_key: str) -> bool:
    """``DANGEROUS CONNECTIONS.`` repeats the title ``Dangerous Connections, v. 1, 2, 3, 4``."""
    key = _title_key(heading)
    if not (key and title_key):
        return False
    return key == title_key or (len(key) >= _MIN_TITLE_KEY and title_key.startswith(key))


def _blocks(element: HtmlElement) -> Iterator[tuple[str, int, str]]:
    """Headings and paragraphs in document order, with inline text gathered into paragraphs."""
    buffer: list[str] = []

    def flush() -> Iterator[tuple[str, int, str]]:
        text = _normalise("".join(buffer))
        buffer.clear()
        if any(ch.isalnum() for ch in text):
            yield ("paragraph", 0, text)

    buffer.append(element.text or "")
    for child in element:
        if not isinstance(child.tag, str):
            buffer.append(child.tail or "")
            continue
        if child.tag in _HEADINGS:
            yield from flush()
            text = _join_spaced_letters(" ".join(_normalise(_inline_text(child)).split()))
            if text:
                kind = (
                    _CONTAINED
                    if child.get(_CONTAINED_ATTRIBUTE)
                    else _TITLE_PAGE
                    if child.get(_TITLE_PAGE_ATTRIBUTE)
                    else "heading"
                )
                yield (kind, int(child.tag[1]), text)
        elif child.tag in _BLOCKS:
            yield from flush()
            classes = (child.get("class") or "").lower()
            text = " ".join(_normalise(_inline_text(child)).split())
            if _is_paragraph_heading(_join_spaced_letters(text), classes):
                text = _join_spaced_letters(text)
                yield ("heading", _PARAGRAPH_HEADING_LEVEL, text)
            elif "stanza" in classes:
                yield from _stanza(child)
            else:
                inner = list(_blocks(child))
                yield from inner
                if any(k != "paragraph" for k, _, _ in inner):
                    yield (_CLOSE, 0, "")
        else:
            buffer.append(_LINE_BREAK if child.tag == "br" else _inline_text(child))
        buffer.append(child.tail or "")
    yield from flush()


_CONTAINED: Final = "contained heading"
_CLOSE: Final = "close"
"""The end of a block element that held a heading."""
_CONTAINED_ATTRIBUTE: Final = "data-chapter-heading"


def _mark_container_headings(body: HtmlElement) -> None:
    """Mark the first heading of each ``<div class="chapter">`` and the like."""
    for element in body.iter():
        if not isinstance(element.tag, str):
            continue
        if "chapter" not in (element.get("class") or "").lower().split():
            continue
        heading = next((e for e in element.iterdescendants() if e.tag in _HEADINGS), None)
        if heading is not None:
            heading.set(_CONTAINED_ATTRIBUTE, "1")


_SPACED_LETTERS: Final = re.compile(r"(?<![^\W\d_])(?:[A-Za-z] ){2,}[A-Za-z](?![^\W\d_])")
"""``C H A P. I``: a word set with a space between its letters."""


def _join_spaced_letters(text: str) -> str:
    return _SPACED_LETTERS.sub(lambda m: m.group().replace(" ", ""), text)


_PARAGRAPH_HEADING_LEVEL: Final = 7
"""Below every ``<h1>`` to ``<h6>``: a heading written as a paragraph."""
_MAX_HEADING_WORDS: Final = 15
_HEADING_CLASS: Final = re.compile(r"\bchap|\bhead")
"""Classes such as ``chapter``, ``chapterhead``, ``head``: the HTML's own word for a heading."""


def _is_paragraph_heading(text: str, classes: str) -> bool:
    """A short block that the markup calls a heading, or that names a chapter on its own."""
    if not text or len(text.split()) > _MAX_HEADING_WORDS:
        return False
    if _HEADING_CLASS.search(classes):
        return True
    return is_chapter_marker(text, in_paragraph=True)


def _stanza(element: HtmlElement) -> Iterator[tuple[str, int, str]]:
    """A stanza is one paragraph with a line break after each verse line."""
    parts = [element.text or ""]
    for child in element:
        if isinstance(child.tag, str):
            if child.tag == "br":
                parts.append(_LINE_BREAK)
            elif child.tag in _BLOCKS or child.tag == "span":
                parts.extend((_LINE_BREAK, _inline_text(child)))
            else:
                parts.append(_inline_text(child))
        parts.append(child.tail or "")
    text = _normalise("".join(parts))
    if any(ch.isalnum() for ch in text):
        yield ("paragraph", 0, text)


_LINE_BREAK: Final = "\u2028"
"""Stands for ``<br>`` until whitespace from the source formatting has been collapsed."""


def _inline_text(element: HtmlElement) -> str:
    parts = [element.text or ""]
    for child in element:
        if isinstance(child.tag, str):
            parts.append(_LINE_BREAK if child.tag == "br" else _inline_text(child))
        parts.append(child.tail or "")
    return "".join(parts)


def _normalise(text: str) -> str:
    """Collapse source whitespace; a ``<br>`` becomes a line break."""
    lines = (" ".join(line.split()) for line in text.split(_LINE_BREAK))
    return "\n".join(line for line in lines if line)


def _collapse(text: str) -> str:
    return " ".join(text.split())


class SentenceSegmenter(Protocol):
    @property
    def label(self) -> str: ...

    @property
    def settings(self) -> dict[str, object]: ...

    def __call__(self, paragraphs: Sequence[str]) -> list[list[Span]]: ...


def html_prose_label(segmentation: str | None = None) -> str:
    """The preprocessing label, available without loading the segmenter."""
    return f"{EXTRACTION_VERSION}-{segmentation or segmentation_label()}"


class GutenbergHtmlProse:
    """A :class:`~novel_popularity.pipeline.Preprocessor` for Gutenberg HTML."""

    def __init__(self, segmenter: SentenceSegmenter | None = None) -> None:
        self._segmenter = segmenter if segmenter is not None else SaTSegmenter()

    @property
    def label(self) -> str:
        return html_prose_label(self._segmenter.label)

    @property
    def settings(self) -> dict[str, object]:
        return {"extraction": EXTRACTION_VERSION, "segmentation": self._segmenter.settings}

    def to_prose(self, raw: str) -> Prose:
        extraction = extract_body(raw)
        report: dict[str, object] = {
            "removed_chars": extraction.removed_chars,
            "dropped_sections": list(extraction.dropped_sections),
            "chaptered": extraction.chaptered,
            "bylines_in_body": extraction.bylines_in_body,
        }
        if extraction.failure is not None:
            logger.warning("no body extracted: %s", extraction.failure)
            report["failure"] = extraction.failure
            return Prose("", (), (), (), extraction.source_chars, report)
        prose = assemble(
            extraction.chapters,
            self._segmenter,
            source_chars=extraction.source_chars,
            report=report,
        )
        return prose if extraction.chaptered else dataclasses.replace(prose, chapters=())
