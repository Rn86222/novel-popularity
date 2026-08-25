"""青空文庫 as a second corpus, and its access ranking as a second outcome.

Only the top 500 works per format have an access figure, so the outcome exists
for 600 of 15,951 works and :meth:`AozoraRanking.attach` drops the rest.
"""

from __future__ import annotations

import hashlib
import logging
import re
import zipfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from .config import data_dir
from .corpus.sentences import MIN_UNIT_WORDS, Prose, is_prose
from .corpus.units import MIN_UNIT_CHARS

logger = logging.getLogger(__name__)

ARCHIVE_NAME: Final = "cards(青空文庫テキストデータ).zip"
CATALOGUE_NAME: Final = "merged_combined_2022_title.csv"
"""``list_person_all_extended`` joined with the 2022 annual access ranking."""

MIN_CHARS: Final = 20_000
"""Works shorter than this are not drawn.

``LEADING_TRIM + MIN_TOKENS`` plus the first token is 14,337, and the Qwen3
tokenizer takes 0.694 tokens per character of this collection's prose (median
over the ranked works), which puts the requirement at 20,663 characters. Set just
under it so the pipeline's token threshold makes the final decision. Keeps 1,817
of 15,279 works: 青空文庫 is short-work heavy.
"""

_RUBY: Final = re.compile(r"《[^》]*》")
_ANNOTATION: Final = re.compile(r"(?<!※)［＃[^［］]*］")
"""An annotation, innermost first (they nest), and never a 外字."""
_RUBY_MARK: Final = "｜"
_COLOPHON_LINE: Final = re.compile(r"^[=\-]*(?:翻訳の?)?底本：", re.MULTILINE)
"""Starts the colophon, which runs to the end of the file.

Anchored to a line start because ``底本`` also occurs in sentences. Spellings in
this archive: ``底本：`` 17,012 files, ``翻訳の底本：`` 101, ``翻訳底本：`` 1, and one
behind a rule of ``=``. 41 files have no colophon.
"""

_LINE_BREAK: Final = re.compile(r"\r\n?")
"""Two files use a bare carriage return, which the rules below would read as no
line break at all."""
_NOTE_RULE: Final = "-" * 55
"""Delimits the block explaining the markup, between the heading and the text."""
_NOTE_LIMIT: Final = 2_000
"""How far in the second rule line may be for the block to be cut. It ends at
character 263 in the median file and 461 at the 99th percentile."""

_MEMBER: Final = re.compile(r"cards/\d{6}/files/(\d+)_[^/]*/[^/]+\.txt$")
"""``cards/<person id>/files/<work id>_<edition>/<the same>.txt``."""

_YEAR: Final = re.compile(r"(1[5-9]\d{2}|20\d{2})")

FICTION_NDC: Final = re.compile(r"\bK?9\d3\b")
"""NDC for 小説・物語 in any literature: 913 Japanese, 933 English, 953 French and
so on, ``K`` for the children's collection. The third digit is the form, so 911
詩歌, 912 戯曲 and 914 随筆 are excluded. The analogue of :data:`FICTION_LOCC`."""
_TERMINAL_RUN: Final = frozenset("。！？…」』.!?\"'”’")

ID_COLUMN: Final = "作品ID"
PERSON_COLUMN: Final = "人物ID"
ROLE_COLUMN: Final = "役割フラグ"
AUTHOR_ROLE: Final = "著者"
AUTHOR_ID_COLUMN: Final = "著者ID"
"""Added by :func:`_catalogue`."""
CLASS_COLUMN: Final = "分類番号"
COUNT_COLUMN: Final = "アクセス数"
FIRST_PUBLISHED_COLUMN: Final = "初出"
RELEASED_COLUMN: Final = "公開日"


def strip_markup(raw: str) -> str:
    """One decoded file reduced to its text: no heading, colophon, ruby or notes.

    Those four and nothing else. 外字 notation (``※［＃…］``) stands for a character
    of the text, so it is left in place.
    """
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


def first_published_year(value: object) -> float:
    """The Gregorian year out of a 初出 field, as ``「中央公論」1920（大正9）年4月``.

    NaN rather than a guess when there is none: the release date is a different
    quantity.
    """
    if not isinstance(value, str):
        return float("nan")
    match = _YEAR.search(value)
    return float(match.group(1)) if match else float("nan")


def sentence_ends(text: str) -> tuple[int, ...]:
    """Index of the last character of each sentence.

    A run of terminal characters ends once, so ``」`` after ``。`` counts once.
    """
    return tuple(
        index
        for index, character in enumerate(text)
        if character in _TERMINAL_RUN
        and (index + 1 == len(text) or text[index + 1] not in _TERMINAL_RUN)
    )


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
    """Characters each work has after :func:`strip_markup`.

    Reads every file, about ten seconds for the collection. The compressed size
    would count ruby and colophon, which are never scored.
    """
    members = _members(archive, stamp)
    with zipfile.ZipFile(archive) as bundle:
        return {
            text_id: len(strip_markup(bundle.read(name).decode("shift_jis", errors="replace")))
            for text_id, name in members.items()
        }


@lru_cache(maxsize=4)
def _catalogue(path: Path, stamp: tuple[int, int]) -> pd.DataFrame:
    """One row per work, keeping the row that carries the ranking.

    A work with a translator has a row per contributor and only one holds the
    access figure; dropping duplicates unsorted loses the outcome for 33. Which
    contributor survives is decided by the ranking rather than by role, so the
    author is resolved separately into :data:`AUTHOR_ID_COLUMN`.
    """
    del stamp
    frame = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    authors = frame[frame[ROLE_COLUMN] == AUTHOR_ROLE].drop_duplicates(ID_COLUMN)
    frame = frame.sort_values(COUNT_COLUMN, na_position="last")
    frame = frame.drop_duplicates(ID_COLUMN, keep="first").reset_index(drop=True)
    frame[AUTHOR_ID_COLUMN] = frame[ID_COLUMN].map(
        dict(zip(authors[ID_COLUMN], authors[PERSON_COLUMN], strict=True))
    )
    return frame


def _digest(*paths: Path) -> str:
    """Identity of these files, in twelve hex characters.

    The archive is hashed by member names and sizes from the central directory:
    reading 264 MB to name a corpus costs more than the identity is worth.
    """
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
        """Works long enough to measure, and narrative fiction unless told otherwise."""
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
        """Draw ``n`` works uniformly from :meth:`eligible`, never by the ranking."""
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
                "%d of %d works still hold 外字 notation, which will be scored as it stands",
                carrying,
                len(found),
            )
        return found


@dataclass(frozen=True)
class AozoraLines:
    """Paragraphs from line breaks, sentence ends from punctuation.

    青空文庫 breaks a line where a paragraph ends, so the flatten-and-segment
    machinery in :mod:`.corpus.sentences` has no hard wrapping to undo here.
    """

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
            # Collapsed for the reason the Gutenberg rule collapses, and it also
            # removes the ideographic space indenting every paragraph.
            unit = " ".join(line.split())
            if is_prose(unit, min_words=self.min_unit_words, min_chars=self.min_unit_chars):
                kept.append(unit)
        text = "\n".join(kept)
        return Prose(text, sentence_ends(text))


@dataclass(frozen=True)
class AozoraRanking:
    """The 2022 annual access ranking as the outcome.

    Reads only the top of the distribution: a work below the cut has no figure
    rather than a small one, and the counts are censored from below at the cut
    (1,738 for the text format, 4,762 for XHTML).

    No ``average_rating`` exists here, so ``rating_shrunk`` cannot be built. Nor
    does ``log_author_ratings_count``: an author's standing could only be summed
    from this same ranking, which would make the control a function of the label.
    """

    root: Path = field(default_factory=lambda: data_dir() / "aozora")

    @property
    def catalogue(self) -> Path:
        return self.root / CATALOGUE_NAME

    @property
    def label(self) -> str:
        return f"aozora-ranking-2022@{_digest(self.catalogue)}"

    def outcomes(self) -> pd.DataFrame:
        """One row per work that has an access figure."""
        frame = _catalogue(self.catalogue, _stamp(self.catalogue))
        ranked = frame[frame[COUNT_COLUMN].notna()]
        author_ids = ranked[AUTHOR_ID_COLUMN].fillna(ranked[PERSON_COLUMN])
        if missing_author := int(ranked[AUTHOR_ID_COLUMN].isna().sum()):
            logger.warning(
                "%d ranked works have no row with role %r; the contributor that "
                "carries the ranking stands in as author_id",
                missing_author,
                AUTHOR_ROLE,
            )
        years = ranked[FIRST_PUBLISHED_COLUMN].map(first_published_year)
        if missing := int(years.isna().sum()):
            logger.warning(
                "%d of %d ranked works have no year in %r, and the comparison drops "
                "rows with a missing column",
                missing,
                len(ranked),
                FIRST_PUBLISHED_COLUMN,
            )
        return pd.DataFrame(
            {
                "text_id": ranked[ID_COLUMN].astype(int).to_numpy(),
                "ratings_count": ranked[COUNT_COLUMN].astype(float).to_numpy(),
                "author_id": author_ids.astype(int).to_numpy(),
                "original_publication_year": years.to_numpy(),
                "collection_year": pd.to_datetime(
                    ranked[RELEASED_COLUMN], errors="coerce"
                ).dt.year.to_numpy(),
            }
        )

    def attach(self, candidates: pd.DataFrame) -> pd.DataFrame:
        """Keep the drawn works that appear in the ranking.

        Joined on ``gutenberg_id``: :func:`~.pipeline.build_corpus` renames
        ``text_id`` before calling this, so joining on ``text_id`` finds nothing.
        """
        column = next((c for c in ("gutenberg_id", "text_id") if c in candidates.columns), None)
        if column is None:
            raise KeyError(
                "candidates carry neither 'gutenberg_id' nor 'text_id', so there is "
                f"nothing to join an outcome to. Columns: {sorted(candidates.columns)}"
            )
        matched = candidates.merge(
            self.outcomes(),
            left_on=column,
            right_on="text_id",
            how="inner",
            validate="one_to_one",
        )
        if column != "text_id":
            matched = matched.drop(columns=["text_id"])
        matched["log_ratings_count"] = np.log1p(matched["ratings_count"])
        logger.info("%d of %d drawn works are in the ranking", len(matched), len(candidates))
        return matched
