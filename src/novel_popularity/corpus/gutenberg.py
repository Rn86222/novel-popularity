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
from dataclasses import asdict, dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Final

import pandas as pd
from datasets import load_dataset

from novel_popularity.config import data_dir, ensure_dir, today

from .gutenberg_html import EXTRACTION_VERSION, extract_body
from .novels import (
    DUPLICATE,
    SELECTION_VERSION,
    BodyProfile,
    body_exclusions,
    catalogue_exclusions,
    drop_duplicates,
)

logger = logging.getLogger(__name__)

MIRROR: Final = "rsync.ibiblio.org::gutenberg-epub"
"""Gutenberg's generated files, ``<id>/pg<id>-images.html`` among them."""

DATASET_ID = "sedthh/gutenberg_english"
REVISION = "28973b04f28fd7be4a6186a042bc26159d4366ca"
"""The catalogue the novels are drawn from: 48,284 English books and their LoC metadata."""

MIN_WORDS: Final = 0
MAX_WORDS: Final[int | None] = None
"""No length bound unless a run names one."""

NO_HTML: Final = "no HTML on the mirror"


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


def selection(*, min_words: int = MIN_WORDS, max_words: int | None = MAX_WORDS) -> pd.DataFrame:
    """Every catalogue book with each reason it is left out; ``exclusion`` is empty for a novel."""
    books = load_catalogue()
    ids = [int(t) for t in books["text_id"]]
    reasons = list(catalogue_exclusions(books))
    candidates = [t for t, r in zip(ids, reasons, strict=True) if not r]
    profiles = body_profiles(candidates)
    _require_fetched([t for t in candidates if t not in profiles])
    n_chars: list[int | None] = []
    n_words: list[int | None] = []
    for index, text_id in enumerate(ids):
        profile = profiles.get(text_id)
        if reasons[index] or profile is None:
            reasons[index] = reasons[index] or NO_HTML
            n_chars.append(None)
            n_words.append(None)
            continue
        n_chars.append(profile.n_chars)
        n_words.append(profile.n_words)
        reasons[index] = "; ".join(
            body_exclusions(profile, min_words=min_words, max_words=max_words)
        )
    books["exclusion"] = reasons
    books["n_chars"] = pd.array(n_chars, dtype="Int64")
    books["n_words"] = pd.array(n_words, dtype="Int64")
    passing = books[books["exclusion"] == ""]
    superseded = drop_duplicates(passing)
    books.loc[superseded.index[superseded], "exclusion"] = DUPLICATE
    logger.info(
        "%d novels of %d to %s words among %d books",
        int((books["exclusion"] == "").sum()),
        min_words,
        max_words if max_words is not None else "any",
        len(books),
    )
    return books


def novel_catalogue(
    *, min_words: int = MIN_WORDS, max_words: int | None = MAX_WORDS
) -> pd.DataFrame:
    """Whole, single prose novels whose body is between ``min_words`` and ``max_words`` long."""
    books = selection(min_words=min_words, max_words=max_words)
    novels = books[books["exclusion"] == ""].drop(columns="exclusion").copy()
    novels["n_chars"] = novels["n_chars"].astype(int)
    novels["n_words"] = novels["n_words"].astype(int)
    return novels.reset_index(drop=True)


def sample_novels(
    n: int, *, seed: int, min_words: int = MIN_WORDS, max_words: int | None = MAX_WORDS
) -> pd.DataFrame:
    """Draw ``n`` novels uniformly at random."""
    catalogue = novel_catalogue(min_words=min_words, max_words=max_words)
    if n >= len(catalogue):
        logger.info("requested %d books, taking all %d available", n, len(catalogue))
        return catalogue
    return catalogue.sample(n=n, random_state=seed).reset_index(drop=True)


def _require_fetched(lacking: list[int]) -> None:
    """Stop unless every candidate without HTML was looked for on the mirror and is not there."""
    unfetched = sorted(set(lacking) - set(_unavailable()))
    if unfetched:
        raise RuntimeError(
            f"{len(unfetched)} candidate books have not been fetched (e.g. {unfetched[:5]}); "
            "run scripts/fetch_gutenberg_html.py"
        )


_PROFILE_PROCESSES: Final = 16


def body_profiles(text_ids: list[int]) -> dict[int, BodyProfile]:
    """The extracted body's profile for each fetched book, cached by digest and rules."""
    digests = _manifest_digests()
    cache_path = html_dir() / "profiles.parquet"
    cached: dict[tuple[int, str], BodyProfile] = {}
    if cache_path.exists():
        frame = pd.read_parquet(cache_path)
        current = frame["extraction"] == EXTRACTION_VERSION
        # Profiles written before the word count was kept are measured again.
        records = frame[current].to_dict("records") if "n_words" in frame else []
        cached = {
            (int(r["text_id"]), str(r["sha256"])): BodyProfile(
                n_chars=int(r["n_chars"]),
                n_words=int(r["n_words"]),
                failure=None if pd.isna(r["failure"]) else str(r["failure"]),
                restarts_under_new_title=int(r["restarts_under_new_title"]),
                bylines_in_body=int(r["bylines_in_body"]),
            )
            for r in records
        }
    wanted = [(t, digests[t]) for t in text_ids if t in digests and html_path(t).exists()]
    pending = [key for key in wanted if key not in cached]
    if pending:
        logger.info("extracting the body of %d books", len(pending))
        with Pool(_PROFILE_PROCESSES) as pool:
            measured = pool.map(_profile, [t for t, _ in pending], chunksize=20)
        cached.update(dict(zip(pending, measured, strict=True)))
        pd.DataFrame(
            [
                {"text_id": t, "sha256": d, "extraction": EXTRACTION_VERSION, **asdict(p)}
                for (t, d), p in cached.items()
            ]
        ).to_parquet(cache_path, index=False)
    return {t: cached[(t, d)] for t, d in wanted}


def _profile(text_id: int) -> BodyProfile:
    extraction = extract_body(html_path(text_id).read_text(encoding="utf-8"))
    return BodyProfile(
        n_chars=sum(len(p) for _, paragraphs in extraction.chapters for p in paragraphs),
        n_words=sum(len(p.split()) for _, paragraphs in extraction.chapters for p in paragraphs),
        failure=extraction.failure,
        restarts_under_new_title=extraction.restarts_under_new_title,
        bylines_in_body=extraction.bylines_in_body,
    )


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
    """Copy the HTML of books not yet on disk from the mirror; record and return those it lacks."""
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
    ensure_dir(html_dir())
    unavailable_path().write_text(json.dumps(missing) + "\n", encoding="utf-8")
    return missing


def unavailable_path() -> Path:
    """The books the last fetch looked for on the mirror and did not find."""
    return html_dir() / "unavailable.json"


def _unavailable() -> list[int]:
    if not unavailable_path().exists():
        return []
    return [int(t) for t in json.loads(unavailable_path().read_text(encoding="utf-8"))]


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
    min_words: int = MIN_WORDS
    max_words: int | None = MAX_WORDS

    @property
    def label(self) -> str:
        bounds = f"words{self.min_words}-{self.max_words or 'any'}"
        return (
            f"gutenberg-novels-{SELECTION_VERSION}-{EXTRACTION_VERSION}-{bounds}"
            f"-from-{DATASET_ID}@{self.revision}"
        )

    def sample(self, n: int, *, seed: int) -> pd.DataFrame:
        return sample_novels(n, seed=seed, min_words=self.min_words, max_words=self.max_words)

    def texts(self, text_ids: list[int]) -> dict[int, str]:
        return load_html(text_ids)
