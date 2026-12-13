"""青空文庫 as a second corpus."""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import re
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from novel_popularity.config import data_dir

from .prose import Prose, Span, assemble
from .units import MIN_UNIT_CHARS, long_enough

logger = logging.getLogger(__name__)

ARCHIVE_NAME: Final = "cards(青空文庫テキストデータ).zip"
CATALOGUE_NAME: Final = "merged_combined_2022_title.csv"
"""The catalogue ``list_person_all_extended``, with the 2022 access ranking joined."""

MIN_CHARS: Final = 20_000
"""Works shorter than this are not drawn. Not yet justified; see docs/PIPELINE.md."""

_RUBY: Final = re.compile(r"《[^》]*》")
_ANNOTATION: Final = re.compile(r"(?<!※)［＃[^［］]*］")
"""An annotation other than a 外字, innermost first since they nest."""
_RUBY_MARK: Final = "｜"
_COLOPHON_LINE: Final = re.compile(r"^[=\-]*(?:翻訳の?)?底本：", re.MULTILINE)
"""Starts the colophon, which runs to the end of the file. Line start only: 底本 occurs in prose."""

_LINE_BREAK: Final = re.compile(r"\r\n?")
"""Some files use a bare carriage return."""
_NOTE_RULE: Final = "-" * 55
"""Delimits the block explaining the markup."""
_NOTE_LIMIT: Final = 2_000
"""The block is cut only if it ends within this many characters."""

_MEMBER: Final = re.compile(r"cards/\d{6}/files/(\d+)_[^/]*/[^/]+\.txt$")
"""``cards/<person id>/files/<work id>_<edition>/<the same>.txt``."""

FICTION_NDC: Final = re.compile(r"\bK?9\d3\b")
"""NDC 小説・物語 in any literature (913, 933, ...; ``K`` for children's books)."""
_TERMINAL_RUN: Final = frozenset("。！？…」』.!?\"'”’")

MIN_UNIT_WORDS: Final = 5
"""Shorter spaced units are dropped as headings unless they end in sentence-final punctuation."""

_LINE_FINAL: Final = frozenset(
    ".!?\u2026"  # full stop, exclamation, question, ellipsis
    "\"'\u201d\u2019\u00bb\u203a"  # the quotation marks that close a line of dialogue
    "\u3002\uff01\uff1f"  # the same three, full width
    "\u300d\u300f"  # the quotation marks that close Japanese dialogue
)
"""No brackets: ``[15]`` and ``{iv}`` are page numbers."""

ID_COLUMN: Final = "作品ID"
ROLE_COLUMN: Final = "役割フラグ"
AUTHOR_ROLE: Final = "著者"
CLASS_COLUMN: Final = "分類番号"


def strip_markup(raw: str) -> str:
    """Remove heading, colophon, ruby and annotations; keep 外字 notation, which is text."""
    body = _LINE_BREAK.sub("\n", raw)
    colophon = _COLOPHON_LINE.search(body)
    if colophon:
        body = body[: colophon.start()]

    first = body.find(_NOTE_RULE)
    second = body.find(_NOTE_RULE, first + len(_NOTE_RULE)) if first != -1 else -1
    if second != -1 and second < _NOTE_LIMIT:
        body = body[second + len(_NOTE_RULE) :]

    body = _RUBY.sub("", body)
    while True:
        stripped = _ANNOTATION.sub("", body)
        if stripped == body:
            break
        body = stripped
    return body.replace(_RUBY_MARK, "").strip()


def gaiji_counts(text: str) -> int:
    """How many 外字 notations the text still holds."""
    return len(_GAIJI.findall(text))


_GAIJI: Final = re.compile(r"※［＃[^］]*］")


def sentence_ends(text: str) -> tuple[int, ...]:
    """Index of the last character of each run of sentence-final characters."""
    return tuple(
        index
        for index, character in enumerate(text)
        if character in _TERMINAL_RUN
        and (index + 1 == len(text) or text[index + 1] not in _TERMINAL_RUN)
    )


def is_prose(
    unit: str, *, min_words: int = MIN_UNIT_WORDS, min_chars: int = MIN_UNIT_CHARS
) -> bool:
    """Whether a line is long enough or ends in sentence-final punctuation."""
    stripped = unit.strip()
    if not stripped:
        return False
    return (
        long_enough(stripped, min_words=min_words, min_chars=min_chars)
        or stripped[-1] in _LINE_FINAL
    )


def sentence_spans(paragraphs: Sequence[str]) -> list[list[Span]]:
    """Sentences end after each run of sentence-final characters; a trailing rest is one more."""
    result: list[list[Span]] = []
    for paragraph in paragraphs:
        spans: list[Span] = []
        start = 0
        for end in sentence_ends(paragraph):
            spans.append((start, end + 1))
            start = end + 1
        if paragraph[start:].strip():
            spans.append((start, len(paragraph)))
        result.append(spans)
    return result


def _stamp(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


@lru_cache(maxsize=4)
def _members(archive: Path, stamp: tuple[int, int]) -> dict[int, str]:
    """Work id to the archive member holding its text, skipping members with no id."""
    del stamp
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
    found = {int(m.group(1)): name for name in names if (m := _MEMBER.match(name))}
    logger.info("%d of %d archive members carry a work id", len(found), len(names))
    return found


@lru_cache(maxsize=4)
def _lengths(archive: Path, stamp: tuple[int, int]) -> dict[int, int]:
    """Characters each work has after :func:`strip_markup`."""
    members = _members(archive, stamp)
    with zipfile.ZipFile(archive) as bundle:
        return {
            text_id: len(strip_markup(bundle.read(name).decode("shift_jis", errors="replace")))
            for text_id, name in members.items()
        }


@lru_cache(maxsize=4)
def _catalogue(path: Path, stamp: tuple[int, int]) -> pd.DataFrame:
    """One row per work: the author's row where there is one, not a translator's."""
    del stamp
    frame = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    frame = frame.sort_values(ROLE_COLUMN, key=lambda role: role != AUTHOR_ROLE, kind="stable")
    return frame.drop_duplicates(ID_COLUMN, keep="first").reset_index(drop=True)


def _digest(*paths: Path) -> str:
    """Twelve hex characters identifying these files; a zip by member names and sizes."""
    digest = hashlib.sha256()
    for path in paths:
        if path.suffix == ".zip":
            with zipfile.ZipFile(path) as bundle:
                for info in bundle.infolist():
                    digest.update(f"{info.filename}:{info.file_size}".encode())
        else:
            digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


@dataclass(frozen=True)
class AozoraCorpus:
    """青空文庫, read from the bulk text download and its catalogue."""

    root: Path = field(default_factory=lambda: data_dir() / "aozora")
    min_chars: int = MIN_CHARS
    fiction_only: bool = True

    @property
    def archive(self) -> Path:
        return self.root / ARCHIVE_NAME

    @property
    def catalogue(self) -> Path:
        return self.root / CATALOGUE_NAME

    @property
    def label(self) -> str:
        return f"aozora@{_digest(self.catalogue, self.archive)}"

    def eligible(self) -> pd.DataFrame:
        """Works at least ``min_chars`` long, and narrative fiction unless told otherwise."""
        frame = _catalogue(self.catalogue, _stamp(self.catalogue)).copy()
        if self.fiction_only:
            fiction = frame[CLASS_COLUMN].fillna("").str.contains(FICTION_NDC)
            logger.info("%d of %d works are 小説・物語 by NDC", int(fiction.sum()), len(frame))
            frame = frame[fiction]
        frame["n_chars"] = frame[ID_COLUMN].map(_lengths(self.archive, _stamp(self.archive)))
        frame = frame[frame["n_chars"] >= self.min_chars]
        logger.info("%d of those are at least %d characters", len(frame), self.min_chars)
        return frame

    def sample(self, n: int, *, seed: int) -> pd.DataFrame:
        """Draw ``n`` works uniformly from :meth:`eligible`."""
        frame = self.eligible()
        rng = np.random.default_rng(seed)
        chosen = rng.choice(len(frame), size=min(n, len(frame)), replace=False)
        drawn = frame.iloc[np.sort(chosen)]
        return pd.DataFrame(
            {
                "text_id": drawn[ID_COLUMN].astype(int).to_numpy(),
                "title": drawn["作品名"].fillna("").astype(str).to_numpy(),
                "author": (
                    drawn["姓"].fillna("").astype(str) + drawn["名"].fillna("").astype(str)
                ).to_numpy(),
                "n_chars": drawn["n_chars"].astype(int).to_numpy(),
            }
        )

    def texts(self, text_ids: list[int]) -> dict[int, str]:
        """The requested works with their markup removed, omitting any absent."""
        members = _members(self.archive, _stamp(self.archive))
        found: dict[int, str] = {}
        with zipfile.ZipFile(self.archive) as bundle:
            for text_id in text_ids:
                name = members.get(int(text_id))
                if name is not None:
                    raw = bundle.read(name).decode("shift_jis", errors="replace")
                    found[int(text_id)] = strip_markup(raw)
        carrying = sum(gaiji_counts(text) > 0 for text in found.values())
        if carrying:
            logger.info(
                "%d of %d works still hold 外字 notation",
                carrying,
                len(found),
            )
        return found


@dataclass(frozen=True)
class AozoraLines:
    """Paragraphs from line breaks, which 青空文庫 puts only at paragraph ends."""

    min_unit_words: int = MIN_UNIT_WORDS
    min_unit_chars: int = MIN_UNIT_CHARS

    @property
    def label(self) -> str:
        return "aozora-lines"

    @property
    def settings(self) -> dict[str, object]:
        return {
            "rule": "lines",
            "min_unit_words": self.min_unit_words,
            "min_unit_chars": self.min_unit_chars,
        }

    def to_prose(self, raw: str) -> Prose:
        kept: list[str] = []
        for line in raw.split("\n"):
            # Also removes the ideographic space indenting each paragraph.
            unit = " ".join(line.split())
            if is_prose(unit, min_words=self.min_unit_words, min_chars=self.min_unit_chars):
                kept.append(unit)
        # Chapters stay empty: strip_markup removes the 見出し annotations that would mark them.
        prose = assemble([("", kept)], sentence_spans, source_chars=len(raw))
        return dataclasses.replace(prose, chapters=())
