"""The narrative body of a Project Gutenberg HTML book, as chapters of paragraphs.

Rules and their grounds are in docs/PIPELINE.md.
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

EXTRACTION_VERSION: Final = "html-body-v12"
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
    r"\[\s*(footnote|illustration|transcriber|sidenote)\b", re.IGNORECASE
)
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

    @property
    def marker(self) -> str | None:
        """The first heading that names a chapter, if any."""
        return next(
            (h.text for h in self.headings if is_chapter_marker(h.text, plain_one=self.plain_one)),
            None,
        )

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
        if chapter_number(sections[first].marker or "") == _UNMARKED_FIRST + 1:
            first = _unmarked_first_chapter(sections, first)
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
            marker = section.marker or section.title
            kind = division(marker) or "number"
            previous = markers[-1].kind if markers else None
            within = previous if previous is not None and previous != kind else None
            markers.append(
                ChapterMarker(marker, chapter_number(marker), division(marker), titled, within)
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
    if not any(s.is_chapter and division(s.marker or "") not in _NARRATIVE for s in sections):
        return None  # A prologue or epilogue alone does not divide a work into chapters.
    with_text = [i for i, s in enumerate(sections) if s.is_chapter and s.paragraphs]
    for index in with_text:
        number = chapter_number(sections[index].marker or "")
        if number is None or number <= _UNMARKED_FIRST + 1:
            return index
    return with_text[0] if with_text else None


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


def _mark_chapters(sections: list[Section]) -> None:
    """Accept a bare-number marker only where it starts or continues a numbered run.

    ``CHAPTER IV`` names its division and is always accepted; ``L. FRANK BAUM``,
    ``522 Broadway.`` and ``Seventh Thousand.`` fit no run and are not chapters, nor are
    numbered entries under ``NOTES`` after the text has begun.
    """
    previous: int | None = None
    began = in_notes = after_division = False
    for section in sections:
        marker = section.marker
        if marker is None:
            in_notes = in_notes or (
                began and section.is_matter and bool(_NOTES_HEADING.match(section.title))
            )
            continue
        number = chapter_number(marker)
        described = has_description(marker)
        fits = described or (
            not in_notes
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
        if fits:
            section.is_chapter = True
            began = began or bool(section.paragraphs)
            in_notes = in_notes and not described
            after_division = division(marker) in _ABOVE_CHAPTER
            if number is not None and not after_division:
                previous = number


_ABOVE_CHAPTER: Final = frozenset({"book", "part", "volume"})
_NARRATIVE: Final = frozenset({"prologue", "epilogue", "proem"})
"""Divisions whose numbers run apart from their chapters': ``BOOK II`` then ``VII``, or ``II``
when the division's heading opens chapter I."""


def _name_key(byline: str) -> str:
    """``By JACK LONDON.`` and ``by Jack London`` name the same author."""
    return re.sub(r"[^a-z]+", " ", byline.lower()).removeprefix("by ").strip()


def _tidy_lines(text: str) -> str:
    return "\n".join(" ".join(line.split()) for line in text.split("\n") if line.strip())


def _strip_notes(paragraphs: list[str], removed: Counter[str]) -> list[str]:
    """Remove bracketed notes typed into the text, which may run over several paragraphs."""
    kept: list[str] = []
    kind: str | None = None
    depth = 0
    for paragraph in paragraphs:
        pieces: list[str] = []
        cursor = 0
        while cursor < len(paragraph):
            if kind is None:
                opening = _NOTE_OPENING.search(paragraph, cursor)
                if opening is None:
                    pieces.append(paragraph[cursor:])
                    break
                pieces.append(paragraph[cursor : opening.start()])
                kind = _NOTE_KINDS[opening.group(1).lower()[:4]]
                depth = 1
                cursor = start = opening.end()
                removed[kind] += opening.end() - opening.start()
            else:
                start = cursor
            for index in range(cursor, len(paragraph)):
                depth += {"[": 1, "]": -1}.get(paragraph[index], 0)
                if depth == 0:
                    removed[kind] += index + 1 - start
                    cursor = index + 1
                    kind = None
                    break
            else:
                removed[kind] += len(paragraph) - start
                cursor = len(paragraph)
        text = _EMPTY_BRACKETS.sub("", "".join(pieces))
        text = _tidy_lines(text)
        if _NAVIGATION.match(text):
            removed["navigation"] += len(text)
        elif any(ch.isalnum() for ch in text):
            kept.append(text)
    return kept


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

    ``<img alt="T">`` followed by ``here was once`` reads ``There was once``; the image
    itself is then dropped as an illustration.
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
        if not isinstance(text, etree._ElementUnicodeResult) or not text.lstrip()[:1].islower():
            continue
        holder = text.getparent()
        if holder is None:
            continue
        restored = letter + text.lstrip()
        if text.is_tail:
            holder.tail = restored
        else:
            holder.text = restored


def _drop_noise(body: HtmlElement, removed: Counter[str]) -> None:
    for element in list(body.iter()):
        if not isinstance(element.tag, str) or element.getparent() is None:
            continue
        kind = _noise_kind(element)
        if kind is None:
            continue
        if kind == "illustration" and element.tag not in _DROPPED_TAGS:
            # A chapter heading can sit inside an illustration's <div class="figcenter">.
            headings = [e for e in element.iterdescendants() if e.tag in _HEADINGS]
            for heading in [h for h in headings if is_chapter_marker(h.text_content())]:
                heading.tail = None
                element.addprevious(heading)
        removed[kind] += len(_collapse(element.text_content()))
        element.drop_tree()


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
    yield Section(headings=[], paragraphs=prose, plain_one=section.plain_one)


def _raw_sections(body: HtmlElement, title_key: str) -> Iterator[Section]:
    blocks = list(_blocks(body))
    plain_one = any(kind == "heading" and numbers_plain_titles(text) for kind, _, text in blocks)
    current = Section(headings=[], plain_one=plain_one)
    for kind, level, text in blocks:
        if kind == "heading":
            # A chapter, matter or title heading opens its own section even with no text since
            # the last heading: the contents list is often a table, which is dropped as noise,
            # and a dedication can sit right above the work's repeated title.
            # A title or matter-like heading right under a chapter marker is that chapter's title.
            under_marker = current.marker is not None and not current.paragraphs
            is_title = _repeats_title(text, title_key) and not under_marker
            matter = _MATTER_HEADING.match(text) and not under_marker
            opens = is_chapter_marker(text, plain_one=plain_one) or matter or is_title
            if current.paragraphs or (opens and current.headings):
                yield current
                current = Section(headings=[], plain_one=plain_one)
            current.is_title = current.is_title or is_title
            current.headings.append(Heading(level, text))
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
            text = " ".join(_normalise(_inline_text(child)).split())
            if text:
                yield ("heading", int(child.tag[1]), text)
        elif child.tag in _BLOCKS:
            yield from flush()
            classes = (child.get("class") or "").lower()
            text = " ".join(_normalise(_inline_text(child)).split())
            if _is_paragraph_heading(text, classes):
                yield ("heading", _PARAGRAPH_HEADING_LEVEL, text)
            elif "stanza" in classes:
                yield from _stanza(child)
            else:
                yield from _blocks(child)
        else:
            buffer.append(_LINE_BREAK if child.tag == "br" else _inline_text(child))
        buffer.append(child.tail or "")
    yield from flush()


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
