"""Sentence spans inside known paragraphs, from SaT (Segment any Text)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import pairwise
from typing import Final

from .prose import Span

SAT_MODEL_ID: Final = "sat-12l-sm"
"""The most accurate general-purpose model in the wtpsplit README benchmark."""

SAT_REVISION: Final = "d70c72a9331b2d5a9e82baad00c64964a23a09bb"


def spans_of(segments: Sequence[str]) -> list[Span]:
    """Spans of segments that concatenate to a text, without their surrounding whitespace."""
    spans: list[Span] = []
    offset = 0
    for segment in segments:
        content = segment.strip()
        if content:
            start = offset + len(segment) - len(segment.lstrip())
            spans.append((start, start + len(content)))
        offset += len(segment)
    return spans


def segmentation_label(model_id: str = SAT_MODEL_ID, revision: str = SAT_REVISION) -> str:
    """Names the segmentation, for :attr:`ScoringMetadata.preprocessing` and directory names."""
    return f"sentences-{model_id}-{revision[:7]}"


@dataclass(frozen=True)
class SegmentationMetadata:
    model_id: str
    revision: str
    dtype: str
    stride: int
    block_size: int

    def label(self) -> str:
        return segmentation_label(self.model_id, self.revision)


class SaTSegmenter:
    """Splits each paragraph into sentences."""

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
    ) -> None:
        # Imported here so the functions above can be tested without the weights.
        from wtpsplit import SaT

        self._sat = SaT(model_id, from_pretrained_kwargs={"revision": revision})
        # float16 gave byte-identical text to float32 at a quarter of the time (docs/pipeline.md).
        if dtype == "float16":
            self._sat.half()
        elif dtype != "float32":
            raise ValueError(f"dtype must be float32 or float16, got {dtype!r}")
        self._sat.to(device)

        self._stride = stride
        self._block_size = block_size
        self._batch_size = batch_size
        self.metadata = SegmentationMetadata(
            model_id=model_id, revision=revision, dtype=dtype, stride=stride, block_size=block_size
        )

    @property
    def label(self) -> str:
        return self.metadata.label()

    @property
    def settings(self) -> dict[str, object]:
        return asdict(self.metadata)

    def __call__(self, paragraphs: Sequence[str]) -> list[list[Span]]:
        """Sentence spans within each paragraph, relative to it.

        The paragraphs go in as one text, since SaT misses boundaries in a short paragraph
        read alone (docs/pipeline.md); a paragraph end always ends a sentence.
        """
        joined = _JOINER.join(paragraphs).replace("\n", " ")
        segments = list(
            self._sat.split(
                joined,
                stride=self._stride,
                block_size=self._block_size,
                batch_size=self._batch_size,
                strip_whitespace=False,
                verbose=False,
            )
        )
        if "".join(segments) != joined:
            raise ValueError("SaT segments do not reconstruct the input")
        return split_at_paragraphs(spans_of(segments), paragraphs)


_JOINER: Final = " "
"""One character, like the line break that will join the paragraphs in the scored text."""


def split_at_paragraphs(spans: Sequence[Span], paragraphs: Sequence[str]) -> list[list[Span]]:
    """Cut spans over paragraphs joined by :data:`_JOINER` at each paragraph's ends."""
    ends = sorted({end for _, end in spans})
    result: list[list[Span]] = []
    offset = 0
    for paragraph in paragraphs:
        start, stop = offset, offset + len(paragraph)
        cuts = [start, *(end for end in ends if start < end < stop), stop]
        local: list[Span] = []
        for cut_start, cut_end in pairwise(cuts):
            piece = paragraph[cut_start - start : cut_end - start]
            if piece.strip():
                lead = len(piece) - len(piece.lstrip())
                local.append((cut_start - start + lead, cut_start - start + len(piece.rstrip())))
        result.append(local)
        offset = stop + len(_JOINER)
    return result
