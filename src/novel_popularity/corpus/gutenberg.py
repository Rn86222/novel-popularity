"""Project Gutenberg novels: drawn from a pinned catalogue, read from the books' HTML.

The HTML comes from Gutenberg's rsync mirror, the bulk route its robot policy allows.
"""

from __future__ import annotations

import hashlib
import json
import logging
import subprocess
import tempfile
import time
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Final

import pandas as pd
from datasets import load_dataset

from novel_popularity.config import data_dir, ensure_dir, today

from .gutenberg_html import readable_chars
from .novels import SELECTION_VERSION, catalogue_exclusions

logger = logging.getLogger(__name__)

MIRROR: Final = "rsync.ibiblio.org::gutenberg-epub"
"""Gutenberg's generated files, ``<id>/pg<id>-images.html`` among them."""

DATASET_ID = "sedthh/gutenberg_english"
REVISION = "28973b04f28fd7be4a6186a042bc26159d4366ca"
"""The catalogue the novels are drawn from: 48,284 English books and their LoC metadata."""

MIN_CHARS: Final = 50_000
"""Default floor on body length. Not yet justified; see docs/PIPELINE.md."""

NO_HTML: Final = "no HTML on disk"
TOO_SHORT: Final = "shorter than the minimum"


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


def load_catalogue() -> pd.DataFrame:
    """Metadata for every book in the snapshot, one row per Gutenberg text."""
    dataset = load_dataset(DATASET_ID, revision=REVISION, split="train")
    rows = [GutenbergBook.from_metadata(json.loads(m)).__dict__ for m in dataset["METADATA"]]
    catalogue = pd.DataFrame(rows)
    logger.info("catalogue: %d books in %s@%s", len(catalogue), DATASET_ID, REVISION[:8])
    return catalogue


def candidate_novels() -> pd.DataFrame:
    """Books the catalogue alone does not rule out; their length needs the HTML."""
    catalogue = load_catalogue()
    reasons = catalogue_exclusions(catalogue)
    logger.info("catalogue rules leave %d of %d books", int((reasons == "").sum()), len(catalogue))
    return catalogue[reasons == ""].reset_index(drop=True)


def novel_catalogue(*, min_chars: int = MIN_CHARS) -> pd.DataFrame:
    """Whole, single prose novels whose body is at least ``min_chars`` long."""
    candidates = candidate_novels()
    lengths = body_lengths([int(t) for t in candidates["text_id"]])
    candidates["n_chars"] = candidates["text_id"].map(lengths)
    missing = int(candidates["n_chars"].isna().sum())
    if missing:
        logger.warning(
            "%d candidates have %s; run scripts/fetch_gutenberg_html.py", missing, NO_HTML
        )
    novels = candidates[candidates["n_chars"] >= min_chars].copy()
    novels["n_chars"] = novels["n_chars"].astype(int)
    logger.info("%d novels are at least %d characters long", len(novels), min_chars)
    return novels.reset_index(drop=True)


def sample_novels(n: int, *, seed: int, min_chars: int = MIN_CHARS) -> pd.DataFrame:
    """Draw ``n`` novels uniformly at random."""
    catalogue = novel_catalogue(min_chars=min_chars)
    if n >= len(catalogue):
        logger.info("requested %d books, taking all %d available", n, len(catalogue))
        return catalogue
    return catalogue.sample(n=n, random_state=seed).reset_index(drop=True)


_LENGTH_PROCESSES: Final = 16


def body_lengths(text_ids: list[int]) -> dict[int, int]:
    """Readable characters between each book's Gutenberg header and footer, cached by digest."""
    digests = _manifest_digests()
    cache_path = html_dir() / "lengths.parquet"
    cached: dict[tuple[int, str], int] = {}
    if cache_path.exists():
        frame = pd.read_parquet(cache_path)
        cached = {(int(t), str(d)): int(n) for t, d, n in frame.itertuples(index=False)}
    wanted = [(t, digests[t]) for t in text_ids if t in digests and html_path(t).exists()]
    pending = [key for key in wanted if key not in cached]
    if pending:
        logger.info("measuring the body of %d books", len(pending))
        with Pool(_LENGTH_PROCESSES) as pool:
            measured = pool.map(_measure, [t for t, _ in pending], chunksize=20)
        cached.update(dict(zip(pending, measured, strict=True)))
        pd.DataFrame(
            [(t, d, n) for (t, d), n in cached.items()], columns=["text_id", "sha256", "n_chars"]
        ).to_parquet(cache_path, index=False)
    return {t: cached[(t, d)] for t, d in wanted}


def _measure(text_id: int) -> int:
    return readable_chars(html_path(text_id).read_text(encoding="utf-8"))


def _manifest_digests() -> dict[int, str]:
    if not manifest_path().exists():
        return {}
    with manifest_path().open(encoding="utf-8") as records:
        return {
            int(r["text_id"]): str(r["sha256"])
            for r in (json.loads(line) for line in records if line.strip())
        }


def html_dir() -> Path:
    return data_dir() / "gutenberg" / "html"


def html_path(text_id: int) -> Path:
    return html_dir() / str(text_id) / f"pg{text_id}-images.html"


_RSYNC_ATTEMPTS: Final = 5
_RSYNC_TIMEOUT_SECONDS: Final = 120
"""Per rsync I/O stall, not per transfer."""


_FETCH_BATCH: Final = 500
"""Books per rsync call: each batch is recorded before the next starts."""


def fetch_html(text_ids: list[int]) -> list[int]:
    """Copy the HTML of books not yet on disk from the mirror. Returns the ids it lacks."""
    _record_unlisted(text_ids)
    pending = [text_id for text_id in text_ids if not html_path(text_id).exists()]
    if pending:
        logger.info("fetching %d of %d books from %s", len(pending), len(text_ids), MIRROR)
    for start in range(0, len(pending), _FETCH_BATCH):
        batch = pending[start : start + _FETCH_BATCH]
        _rsync([f"{t}/pg{t}-images.html" for t in batch], ensure_dir(html_dir()))
        _record_unlisted(batch)
        logger.info("fetched %d of %d pending books", start + len(batch), len(pending))
    missing = [text_id for text_id in text_ids if not html_path(text_id).exists()]
    if missing:
        logger.warning("%d books have no HTML on the mirror: %s", len(missing), missing[:10])
    return missing


def _rsync(relative_paths: list[str], destination: Path) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".txt") as listing:
        listing.write("\n".join(relative_paths) + "\n")
        listing.flush()
        command = [
            "rsync",
            "--times",
            "--partial",
            f"--timeout={_RSYNC_TIMEOUT_SECONDS}",
            f"--files-from={listing.name}",
            f"{MIRROR}/",
            str(destination),
        ]
        for attempt in range(1, _RSYNC_ATTEMPTS + 1):
            result = subprocess.run(command, capture_output=True, text=True, check=False)
            # 23: some files were missing on the mirror, which the caller reports.
            if result.returncode in (0, 23):
                return
            if attempt == _RSYNC_ATTEMPTS:
                raise RuntimeError(f"rsync failed after {attempt} attempts: {result.stderr}")
            backoff = 2.0**attempt
            logger.warning(
                "rsync exited %d (attempt %d, retrying in %.0fs): %s",
                result.returncode,
                attempt,
                backoff,
                result.stderr.strip(),
            )
            time.sleep(backoff)


def manifest_path() -> Path:
    return html_dir() / "manifest.jsonl"


def _record_unlisted(text_ids: list[int]) -> None:
    """Note the digest and mirror timestamp of each file on disk that the manifest lacks.

    Gutenberg regenerates these files monthly, so the record is what pins the text.
    """
    listed: set[int] = set()
    if manifest_path().exists():
        with manifest_path().open(encoding="utf-8") as records:
            listed = {int(json.loads(line)["text_id"]) for line in records if line.strip()}
    unlisted = [t for t in text_ids if t not in listed and html_path(t).exists()]
    if not unlisted:
        return
    with ensure_dir(html_dir()).joinpath(manifest_path().name).open("a", encoding="utf-8") as out:
        for text_id in unlisted:
            path = html_path(text_id)
            record = {
                "text_id": text_id,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "mirror_mtime": int(path.stat().st_mtime),
                "fetched": today(),
            }
            out.write(json.dumps(record) + "\n")


def load_html(text_ids: list[int]) -> dict[int, str]:
    """The HTML of each requested book that has been fetched."""
    texts: dict[int, str] = {}
    for text_id in text_ids:
        path = html_path(text_id)
        if path.exists():
            texts[text_id] = path.read_text(encoding="utf-8")
    missing = len(text_ids) - len(texts)
    if missing:
        logger.warning(
            "%d of %d books have no HTML under %s; run scripts/fetch_gutenberg_html.py",
            missing,
            len(text_ids),
            html_dir(),
        )
    return texts


@dataclass(frozen=True)
class GutenbergCorpus:
    """Novels drawn from the pinned catalogue, read as HTML; a :class:`~.base.Corpus`."""

    revision: str = REVISION
    min_chars: int = MIN_CHARS

    @property
    def label(self) -> str:
        return (
            f"gutenberg-novels-{SELECTION_VERSION}-min{self.min_chars}"
            f"-from-{DATASET_ID}@{self.revision}"
        )

    def sample(self, n: int, *, seed: int) -> pd.DataFrame:
        return sample_novels(n, seed=seed, min_chars=self.min_chars)

    def texts(self, text_ids: list[int]) -> dict[int, str]:
        return load_html(text_ids)
