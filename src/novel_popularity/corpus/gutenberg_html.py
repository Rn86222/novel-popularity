"""The narrative body of a Project Gutenberg HTML book, as chapters of paragraphs.

Rules and their grounds are in docs/PIPELINE.md.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Final, Protocol

from lxml import html as lxml_html
from lxml.html import HtmlElement

from .chapter_markers import is_chapter_marker
from .prose import Prose, Span, assemble
from .sentences import SaTSegmenter, segmentation_label

logger = logging.getLogger(__name__)

EXTRACTION_VERSION: Final = "html-body-v2"
"""Part of the preprocessing label: bump it whenever a rule below changes the output."""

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
_DROPPED_TAGS: Final = frozenset(
    {"table", "img", "figure", "figcaption", "script", "style", "head", "title", "hr", "map"}
)

_NOISE_CLASS_PREFIXES: Final = {
    "page number": ("pagenum", "pageno", "page-num", "pgnum"),
    "illustration": ("fig", "illus", "img", "image", "caption"),
    "footnote": ("footnote", "fnanchor", "fn-", "fnote"),
    "transcriber's note": ("tnote", "transnote", "trans-note", "transcriber"),
    "table of contents": ("toc",),
}
"""Classes the Distributed Proofreaders and Gutenberg stylesheets give to non-narrative text."""

_FOOTNOTE_MARKER: Final = re.compile(r"^\s*\[?\s*(\d{1,3}|[A-Za-z*†‡§])\s*\]?\s*$")

_MATTER_HEADING: Final = re.compile(
    r"^(?:(?:table of )?contents|list of|illustrations|preface|foreword|introduction|"
    r"introductory|dedicat|acknowledg|(?:author'?s |editor'?s |translator'?s )?notes?\b|"
    r"foot-?notes|end-?notes|transcriber|glossary|index\b|appendix|bibliograph|errata|"
    r"advertisement|books by|works by|by the same author|uniform with|the end\b|finis\b|"
    r"colophon|publisher)",
    re.IGNORECASE,
)
"""A heading of front or back matter."""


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

_THE_END: Final = re.compile(r"^\s*(?:the\s+end|finis)\W*$", re.IGNORECASE)
_LISTING: Final = re.compile(
    r"\bprice\b|\b\d+(?:mo|vo)\b|\b(?:cloth|boards|postpaid|post-paid)\b|\$\s?\d|"
    r"\b\d+s\.\s?(?:\d+d\.)?|\bprinted by\b|\bpublishers?\b",
    re.IGNORECASE,
)
"""Prices, formats and imprints: the vocabulary of a publisher's catalogue."""
_MIN_LISTINGS: Final = 3
_LISTING_SHARE: Final = 0.2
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

    @property
    def title(self) -> str:
        return " / ".join(h.text for h in self.headings)

    @property
    def level(self) -> int:
        return min((h.level for h in self.headings), default=7)

    @property
    def is_chapter(self) -> bool:
        return any(is_chapter_marker(h.text) for h in self.headings)

    @property
    def is_matter(self) -> bool:
        return any(_MATTER_HEADING.match(h.text) for h in self.headings)


@dataclass(frozen=True)
class Extraction:
    """The body, or why there is none, and what was removed on the way."""

    chapters: tuple[tuple[str, tuple[str, ...]], ...]
    source_chars: int
    """Readable characters between the Gutenberg header and footer, before any rule here."""
    removed_chars: dict[str, int]
    dropped_sections: tuple[str, ...]
    failure: str | None = None


def extract_body(document: str) -> Extraction:
    """Chapters of paragraphs from a Gutenberg ``pg<id>-images.html`` file."""
    body = _body(document)
    source_chars = len(_collapse(body.text_content()))
    removed = Counter[str]()
    _drop_noise(body, removed)

    sections = list(_sections(body))
    first = next((i for i, s in enumerate(sections) if s.is_chapter), None)
    if first is None:
        return Extraction(
            (),
            source_chars,
            dict(removed),
            tuple(s.title for s in sections),
            failure="no chapter headings",
        )

    last = max(i for i, s in enumerate(sections) if s.is_chapter)
    chapter_level = sections[first].level
    kept: list[Section] = []
    dropped = [s.title for s in sections[:first]]
    for index in range(first, len(sections)):
        section = sections[index]
        if index > last and (section.is_matter or section.level <= chapter_level):
            dropped.extend(s.title for s in sections[index:])
            break
        if section.is_matter:
            dropped.append(section.title)
        else:
            kept.append(section)

    chapters: list[tuple[str, list[str]]] = []
    for section in kept:
        if section.is_chapter or not chapters:
            chapters.append((section.title, []))
        chapters[-1][1].extend(_strip_notes(section.paragraphs, removed))
    if chapters:
        title, paragraphs = chapters[-1]
        chapters[-1] = (title, _cut_trailing_matter(paragraphs, removed))

    return Extraction(
        chapters=tuple((title, tuple(paragraphs)) for title, paragraphs in chapters if paragraphs),
        source_chars=source_chars,
        removed_chars=dict(removed),
        dropped_sections=tuple(dropped),
    )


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
        if any(ch.isalnum() for ch in text):
            kept.append(text)
    return kept


def _cut_trailing_matter(paragraphs: list[str], removed: Counter[str]) -> list[str]:
    """End the last chapter at ``THE END`` or where a run of publisher's listings begins."""
    end = next((i for i, p in enumerate(paragraphs) if _THE_END.match(p)), len(paragraphs))
    listing = [bool(_LISTING.search(p)) for p in paragraphs[:end]]
    for start in (i for i, is_listing in enumerate(listing) if is_listing):
        tail = listing[start:]
        if sum(tail) >= _MIN_LISTINGS and sum(tail) >= _LISTING_SHARE * len(tail):
            end = start
            while end > 0 and len(paragraphs[end - 1].split()) < _MIN_UNIT_WORDS:
                end -= 1
            break
    removed["trailing matter"] += sum(len(p) for p in paragraphs[end:])
    return paragraphs[:end]


def readable_chars(document: str) -> int:
    """Characters of text between the Gutenberg header and footer, whitespace collapsed."""
    return len(_collapse(_body(document).text_content()))


def _body(document: str) -> HtmlElement:
    """The ``<body>`` with Gutenberg's header, footer and licence removed."""
    root = lxml_html.document_fromstring(document)
    if not isinstance(root, HtmlElement):
        raise TypeError(f"lxml parsed the document as {type(root).__name__}, not HTML")
    body = root.body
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
    return body


def _drop_noise(body: HtmlElement, removed: Counter[str]) -> None:
    for element in list(body.iter()):
        if not isinstance(element.tag, str) or element.getparent() is None:
            continue
        kind = _noise_kind(element)
        if kind is not None:
            removed[kind] += len(_collapse(element.text_content()))
            element.drop_tree()


def _noise_kind(element: HtmlElement) -> str | None:
    tag = element.tag
    if tag in _DROPPED_TAGS:
        return "table" if tag == "table" else "illustration" if tag != "hr" else "rule"
    classes = (element.get("class") or "").lower().split()
    for kind, prefixes in _NOISE_CLASS_PREFIXES.items():
        if any(c.startswith(prefixes) for c in classes):
            return kind
    if tag in ("a", "sup") and _FOOTNOTE_MARKER.match(element.text_content()):
        href = element.get("href") or "".join(a.get("href") or "" for a in element.iter("a"))
        if href.startswith("#"):
            return "footnote"
    return None


def _sections(body: HtmlElement) -> Iterator[Section]:
    current = Section(headings=[])
    for kind, level, text in _blocks(body):
        if kind == "heading":
            # A chapter or matter heading opens its own section even with no text since the
            # last heading: the contents list is often a table, which is dropped as noise.
            opens = is_chapter_marker(text) or _MATTER_HEADING.match(text)
            if current.paragraphs or (opens and current.headings):
                yield current
                current = Section(headings=[])
            current.headings.append(Heading(level, text))
        else:
            current.paragraphs.append(text)
    yield current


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
        }
        if extraction.failure is not None:
            logger.warning("no body extracted: %s", extraction.failure)
            report["failure"] = extraction.failure
            return Prose("", (), (), (), extraction.source_chars, report)
        return assemble(
            extraction.chapters,
            self._segmenter,
            source_chars=extraction.source_chars,
            report=report,
        )
