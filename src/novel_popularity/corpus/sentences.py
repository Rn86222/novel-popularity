"""Reduce a Gutenberg text to prose: a line break is a paragraph break where SaT ends a sentence.

Why, and how accurate it is, is in docs/PIPELINE.md.
"""

from __future__ import annotations

import re
from collections.abc import Container, Sequence
from dataclasses import asdict, dataclass
from typing import Final

from .units import MIN_UNIT_CHARS, long_enough

SAT_MODEL_ID: Final = "sat-12l-sm"
"""Trained on corrupted punctuation and case, which suits input with its line breaks flattened."""

SAT_REVISION: Final = "d70c72a9331b2d5a9e82baad00c64964a23a09bb"

MIN_UNIT_WORDS: Final = 5
"""Shorter units are dropped as headings unless they end in sentence-final punctuation."""

_TERMINAL: Final = frozenset(
    ".!?\u2026"  # full stop, exclamation, question, ellipsis
    "\"'\u201d\u2019\u00bb\u203a"  # the quotation marks that close a line of dialogue
    "\u3002\uff01\uff1f"  # the same three, full width
    "\u300d\u300f"  # the quotation marks that close Japanese dialogue
)
"""No brackets: ``[15]`` and ``{iv}`` are page numbers."""


_CHUNK = re.compile(r"\S+")
_NEWLINE = re.compile(r"[\r\n]")


@dataclass(frozen=True)
class Flattened:
    """A text with every whitespace run replaced by a single space."""

    text: str
    break_positions: tuple[int, ...]
    """Index in :attr:`text` of each space that replaced a run containing a newline."""


@dataclass(frozen=True)
class Prose:
    """Text ready to be scored, with the sentence boundaries found inside it."""

    text: str
    sentence_ends: tuple[int, ...]
    """Index in :attr:`text` of the last character of each sentence."""

    @property
    def n_sentences(self) -> int:
        return len(self.sentence_ends)


def flatten(raw: str) -> Flattened:
    """Collapse all whitespace, recording which runs held a line break."""
    pieces: list[str] = []
    breaks: list[int] = []
    length = 0
    previous_end = 0

    for match in _CHUNK.finditer(raw):
        if pieces:
            if _NEWLINE.search(raw, previous_end, match.start()):
                breaks.append(length)
            pieces.append(" ")
            length += 1
        pieces.append(match.group())
        length += len(match.group())
        previous_end = match.end()

    return Flattened("".join(pieces), tuple(breaks))


def sentence_ends(segments: Sequence[str]) -> frozenset[int]:
    """Index of the last non-space character of each segment (segments concatenate to the text)."""
    ends: list[int] = []
    offset = 0
    for segment in segments:
        content = segment.rstrip()
        if content:
            ends.append(offset + len(content) - 1)
        offset += len(segment)
    return frozenset(ends)


def is_prose(
    unit: str, *, min_words: int = MIN_UNIT_WORDS, min_chars: int = MIN_UNIT_CHARS
) -> bool:
    """Whether a unit is long enough or ends in sentence-final punctuation."""
    stripped = unit.strip()
    if not stripped:
        return False
    return (
        long_enough(stripped, min_words=min_words, min_chars=min_chars) or stripped[-1] in _TERMINAL
    )


def assemble(
    flattened: Flattened,
    ends: Container[int],
    *,
    min_words: int = MIN_UNIT_WORDS,
    min_chars: int = MIN_UNIT_CHARS,
) -> Prose:
    """Make line breaks at sentence ends paragraph breaks, and drop units that are not prose."""
    characters = list(flattened.text)
    for position in flattened.break_positions:
        if position - 1 in ends:
            characters[position] = "\n"

    pieces: list[str] = []
    kept_ends: list[int] = []
    cursor = 0
    start = 0
    text = "".join(characters)

    for unit in text.split("\n"):
        stop = start + len(unit)
        if is_prose(unit, min_words=min_words, min_chars=min_chars):
            pieces.append(unit)
            kept_ends.extend(
                cursor + index - start for index in range(start, stop) if index in ends
            )
            last = cursor + len(unit) - 1
            if last >= cursor and (not kept_ends or kept_ends[-1] != last):
                kept_ends.append(last)
            cursor += len(unit) + 1
        start = stop + 1

    return Prose("\n".join(pieces), tuple(kept_ends))


def segmentation_label(model_id: str = SAT_MODEL_ID, revision: str = SAT_REVISION) -> str:
    """Names the segmentation, for :attr:`ScoringMetadata.preprocessing` and directory names."""
    return f"sentences-{model_id}-{revision[:7]}"


@dataclass(frozen=True)
class SegmentationMetadata:
    """What decided the sentence boundaries, recorded with the text they produced."""

    model_id: str
    revision: str
    dtype: str
    stride: int
    block_size: int
    min_unit_words: int
    min_unit_chars: int

    def label(self) -> str:
        """Short form for :attr:`ScoringMetadata.preprocessing`."""
        return segmentation_label(self.model_id, self.revision)


class SaTSegmenter:
    """Sentence boundaries from SaT, and prose assembled from them."""

    def __init__(
        self,
        model_id: str = SAT_MODEL_ID,
        *,
        revision: str = SAT_REVISION,
        device: str = "cuda",
        dtype: str = "float16",
        stride: int = 64,
        block_size: int = 512,
        batch_size: int = 32,
        min_unit_words: int = MIN_UNIT_WORDS,
        min_unit_chars: int = MIN_UNIT_CHARS,
    ) -> None:
        # Imported here so the functions above can be tested without the weights.
        from wtpsplit import SaT

        self._sat = SaT(model_id, from_pretrained_kwargs={"revision": revision})
        if dtype == "float16":
            self._sat.half()
        elif dtype != "float32":
            raise ValueError(f"dtype must be float32 or float16, got {dtype!r}")
        self._sat.to(device)

        self._stride = stride
        self._block_size = block_size
        self._batch_size = batch_size
        self._min_unit_words = min_unit_words
        self._min_unit_chars = min_unit_chars
        self.metadata = SegmentationMetadata(
            model_id=model_id,
            revision=revision,
            dtype=dtype,
            stride=stride,
            block_size=block_size,
            min_unit_words=min_unit_words,
            min_unit_chars=min_unit_chars,
        )

    @property
    def label(self) -> str:
        return self.metadata.label()

    @property
    def settings(self) -> dict[str, object]:
        return asdict(self.metadata)

    def segment(self, text: str) -> list[str]:
        """Split flattened text into sentences that concatenate back to it."""
        segments: list[str] = list(
            self._sat.split(
                text,
                stride=self._stride,
                block_size=self._block_size,
                batch_size=self._batch_size,
                strip_whitespace=False,
                verbose=False,
            )
        )
        if "".join(segments) != text:
            raise ValueError(
                "segments do not reconstruct the input, so their offsets would be wrong"
            )
        return segments

    def to_prose(self, raw: str) -> Prose:
        """Reduce one raw Gutenberg text to prose."""
        flattened = flatten(raw)
        if not flattened.text:
            return Prose("", ())
        ends = sentence_ends(self.segment(flattened.text))
        return assemble(
            flattened,
            ends,
            min_words=self._min_unit_words,
            min_chars=self._min_unit_chars,
        )
