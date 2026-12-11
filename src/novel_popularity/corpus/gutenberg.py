"""Project Gutenberg texts, from a Hugging Face snapshot pinned to a commit."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any

import pandas as pd
from datasets import load_dataset

logger = logging.getLogger(__name__)

DATASET_ID = "sedthh/gutenberg_english"
REVISION = "28973b04f28fd7be4a6186a042bc26159d4366ca"
"""48,284 English books, Project Gutenberg header and licence already removed."""

FICTION_LOCC = frozenset({"PZ"})
"""LoC class for fiction. PR and PS are left out: they also cover poetry, drama and essays."""

_FICTION_SUBJECT = re.compile(r"\bfiction\b", re.IGNORECASE)
"""LoC subject headings mark novels with a "-- Fiction" subdivision."""

MIN_CHARS = 50_000
"""Books shorter than this are not drawn. Not yet justified; see docs/PIPELINE.md."""


@dataclass(frozen=True)
class GutenbergBook:
    text_id: int
    title: str
    author: str | None
    subjects: str
    locc: str

    @classmethod
    def from_metadata(cls, metadata: dict[str, Any]) -> GutenbergBook:
        authors = metadata.get("authors") or ""
        return cls(
            text_id=int(metadata["text_id"]),
            # Gutenberg titles carry embedded newlines for subtitles.
            title=" ".join(str(metadata.get("title") or "").split()),
            # The first of several authors is the novelist; the rest are translators etc.
            author=authors.split(";")[0].strip() or None,
            subjects=str(metadata.get("subjects") or ""),
            locc=str(metadata.get("locc") or ""),
        )


def _is_fiction(subjects: str, locc: str) -> bool:
    if any(code.strip() in FICTION_LOCC for code in locc.split(";")):
        return True
    return bool(_FICTION_SUBJECT.search(subjects))


def load_catalogue() -> pd.DataFrame:
    """Metadata for every book in the snapshot, one row per Gutenberg text."""
    dataset = load_dataset(DATASET_ID, revision=REVISION, split="train")
    rows = []
    for metadata_json, n_chars in zip(
        dataset["METADATA"], (len(t) for t in dataset["TEXT"]), strict=True
    ):
        book = GutenbergBook.from_metadata(json.loads(metadata_json))
        rows.append({**book.__dict__, "n_chars": n_chars})

    catalogue = pd.DataFrame(rows)
    logger.info("catalogue: %d books in %s@%s", len(catalogue), DATASET_ID, REVISION[:8])
    return catalogue


def fiction_catalogue(*, min_chars: int = MIN_CHARS) -> pd.DataFrame:
    """The subset that is book-length narrative fiction."""
    catalogue = load_catalogue()
    is_fiction = [
        _is_fiction(subjects, locc)
        for subjects, locc in zip(catalogue["subjects"], catalogue["locc"], strict=True)
    ]
    selected = catalogue[pd.Series(is_fiction, index=catalogue.index)]
    selected = selected[selected["n_chars"] >= min_chars]
    logger.info(
        "fiction: %d of %d books are book-length narrative fiction",
        len(selected),
        len(catalogue),
    )
    return selected.reset_index(drop=True)


def sample_fiction(n: int, *, seed: int, min_chars: int = MIN_CHARS) -> pd.DataFrame:
    """Draw ``n`` novels uniformly at random."""
    catalogue = fiction_catalogue(min_chars=min_chars)
    if n >= len(catalogue):
        logger.info("requested %d books, taking all %d available", n, len(catalogue))
        return catalogue
    return catalogue.sample(n=n, random_state=seed).reset_index(drop=True)


def load_texts(text_ids: list[int], *, batch_size: int = 256) -> dict[int, str]:
    """Full text for the requested ids, streamed so the whole 17 GB is never in memory."""
    wanted = set(text_ids)
    dataset = load_dataset(DATASET_ID, revision=REVISION, split="train")
    texts: dict[int, str] = {}
    for batch in dataset.iter(batch_size=batch_size):
        for metadata_json, text in zip(batch["METADATA"], batch["TEXT"], strict=True):
            text_id = int(json.loads(metadata_json)["text_id"])
            if text_id in wanted:
                texts[text_id] = text
        if len(texts) == len(wanted):
            break
    missing = wanted - set(texts)
    if missing:
        logger.warning(
            "%d requested ids are not in the snapshot: %s", len(missing), sorted(missing)[:5]
        )
    return texts


@dataclass(frozen=True)
class GutenbergCorpus:
    """The pinned Gutenberg snapshot, as a :class:`~.base.Corpus`."""

    revision: str = REVISION
    min_chars: int = MIN_CHARS

    @property
    def label(self) -> str:
        return f"{DATASET_ID}@{self.revision}"

    def sample(self, n: int, *, seed: int) -> pd.DataFrame:
        return sample_fiction(n, seed=seed, min_chars=self.min_chars)

    def texts(self, text_ids: list[int]) -> dict[int, str]:
        return load_texts(text_ids)
