"""Corpus draw -> preprocessed prose -> surprisal sequences, each stage cached on disk."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import pandas as pd
from tqdm import tqdm

from .config import Run, ensure_dir, output_dir, resolve_run
from .corpus import Chapter, Corpus, Prose, Span
from .surprisal import (
    AGGREGATION_VERSION,
    HFSurprisalScorer,
    ScoredDocument,
    ScoringMetadata,
    aggregate,
    token_offsets,
)

logger = logging.getLogger(__name__)


CORPUS_SEED = 20260817


def corpus_run(source: Corpus, n_books: int, *, seed: int, date: str) -> Run:
    """The run holding a draw of ``n_books`` from ``source`` under ``seed``."""
    return resolve_run(
        "corpus",
        {"corpus": source.label, "n_books": n_books, "seed": seed},
        (source.label, f"n{n_books}", f"seed{seed}"),
        date=date,
    )


def build_corpus(
    source: Corpus,
    n_books: int,
    *,
    seed: int = CORPUS_SEED,
    date: str,
    force: bool = False,
) -> pd.DataFrame:
    """Draw ``n_books`` novels uniformly at random, caching the draw in its run."""
    run = corpus_run(source, n_books, seed=seed, date=date)
    path = run.directory / "draw.parquet"
    if path.exists() and not force:
        logger.info("using cached draw %s", path)
        return pd.read_parquet(path)
    draw = source.sample(n_books, seed=seed)
    logger.info("drew %d novels from %s with seed %d", len(draw), source.label, seed)
    draw.to_parquet(ensure_dir(run.save().directory) / "draw.parquet", index=False)
    return draw


def prose_run(preprocessing: str, *, corpus: str, date: str) -> Run:
    """The run holding text from ``corpus`` reduced by this preprocessing."""
    return resolve_run(
        "prose",
        {"preprocessing": preprocessing, "corpus": corpus},
        (corpus, preprocessing),
        date=date,
    )


def scoring_run(metadata: ScoringMetadata, *, prose_slug: str, date: str) -> Run:
    """The run holding surprisal computed under these settings from ``prose_slug``."""
    settings: dict[str, object] = {
        "model_id": metadata.model_id,
        "model_revision": metadata.revision,
        "tokenizer_id": metadata.tokenizer_id,
        "dtype": metadata.dtype,
        "window_size": metadata.window_size,
        "context_prefix": metadata.context_prefix,
        "batch_size": metadata.batch_size,
        "preprocessing": metadata.preprocessing,
        "prose_run": prose_slug,
    }
    if metadata.entropy:
        # Only when set, so runs made before entropy existed keep their settings.
        settings["entropy"] = True
    model_name = metadata.model_id.split("/")[-1]
    return resolve_run(
        "scores",
        settings,
        (
            f"{model_name}-{metadata.revision[:7]}",
            f"w{metadata.window_size}-c{metadata.context_prefix}",
            metadata.preprocessing,
        ),
        date=date,
    )


def surprisal_dir(run: Run) -> Path:
    return surprisal_dir_of(run.directory)


def surprisal_dir_of(scores: Path) -> Path:
    return scores / "surprisal"


class Preprocessor(Protocol):
    """Reduces one raw text to the prose that will be scored."""

    @property
    def label(self) -> str:
        """Names the rule; part of the scoring comparability key."""

    @property
    def settings(self) -> dict[str, object]:
        """Everything else needed to reproduce the text."""

    def to_prose(self, raw: str) -> Prose: ...


@dataclass(frozen=True)
class StoredProse:
    """Preprocessed text on disk, with its units and what produced it."""

    text_id: int
    label: str
    text: str
    sentences: tuple[Span, ...]
    paragraphs: tuple[Span, ...]
    chapters: tuple[Chapter, ...]
    retention: float
    """Share of the source's readable characters kept."""
    settings: dict[str, object]
    report: dict[str, object]

    def save(self, path: Path) -> None:
        path.write_text(
            json.dumps(
                {
                    "text_id": self.text_id,
                    "label": self.label,
                    "text": self.text,
                    "sentences": [list(span) for span in self.sentences],
                    "paragraphs": [list(span) for span in self.paragraphs],
                    "chapters": [[c.start, c.end, c.title] for c in self.chapters],
                    "retention": self.retention,
                    "settings": self.settings,
                    "report": self.report,
                }
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> StoredProse:
        record = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            text_id=int(record["text_id"]),
            label=str(record["label"]),
            text=str(record["text"]),
            sentences=tuple((int(s), int(e)) for s, e in record["sentences"]),
            paragraphs=tuple((int(s), int(e)) for s, e in record["paragraphs"]),
            chapters=tuple(Chapter(int(s), int(e), str(t)) for s, e, t in record["chapters"]),
            retention=float(record["retention"]),
            settings=dict(record["settings"]),
            report=dict(record["report"]),
        )


def prepare_prose(
    corpus: pd.DataFrame,
    preprocessor: Preprocessor,
    run: Run,
    *,
    source: Corpus,
    force: bool = False,
) -> int:
    """Write the preprocessed text of each book in ``corpus``. Returns how many."""
    if run.settings.get("preprocessing") != preprocessor.label:
        raise ValueError(
            f"run {run.slug} holds {run.settings.get('preprocessing')!r} but the "
            f"preprocessor is {preprocessor.label!r}"
        )
    destination = ensure_dir(run.save().directory)
    ids = [int(str(value)) for value in corpus["text_id"]]
    pending = [
        text_id for text_id in ids if force or not (destination / f"{text_id}.json").exists()
    ]
    logger.info(
        "%d of %d books need preprocessing as %s", len(pending), len(ids), preprocessor.label
    )
    if not pending:
        return 0

    texts = source.texts(pending)
    written = 0
    empty = 0
    for text_id in tqdm(pending, desc="preprocessing", unit="book"):
        raw = texts.get(text_id)
        if not raw:
            logger.warning("%d is not in the corpus snapshot", text_id)
            continue
        prose = preprocessor.to_prose(raw)
        retention = prose.retention
        if not prose.text:
            # Not written, so the next pass retries it and reports it again.
            empty += 1
            continue
        StoredProse(
            text_id=text_id,
            label=preprocessor.label,
            text=prose.text,
            sentences=prose.sentences,
            paragraphs=prose.paragraphs,
            chapters=prose.chapters,
            retention=retention,
            settings=preprocessor.settings,
            report=prose.report,
        ).save(destination / f"{text_id}.json")
        written += 1

    _report_empty(empty, written, preprocessor.label)
    return written


def _report_empty(empty: int, written: int, label: str) -> None:
    """Warn about books with no prose; raise if every book lost all of it."""
    if empty:
        logger.warning("%d books reduced to no prose at all under %r", empty, label)
    if empty and not written:
        raise ValueError(
            f"{label!r} reduced every one of {empty} books to nothing. The usual cause "
            "is a writing system whose words the rule cannot count; see MIN_UNIT_CHARS"
        )


def score_corpus(
    corpus: pd.DataFrame,
    scorer: HFSurprisalScorer,
    run: Run,
    prose: Run,
    *,
    force: bool = False,
) -> int:
    """Compute surprisal for every book, one ``.npz`` each. Returns how many hold a sequence."""
    destination = ensure_dir(surprisal_dir(run.save()))
    source = prose.directory
    scored = 0
    for value in tqdm(corpus["text_id"], desc="scoring", unit="book"):
        text_id = int(str(value))
        document = _load_or_score(
            destination / f"{text_id}.npz",
            source / f"{text_id}.json",
            scorer,
            force=force,
        )
        if document is not None:
            scored += 1
    logger.info("%d of %d books hold a sequence", scored, len(corpus))
    return scored


def _needs_scoring(path: Path, scorer: HFSurprisalScorer, *, force: bool) -> bool:
    """Whether the cache is missing, unreadable or from different settings."""
    if force or not path.exists():
        return True
    try:
        cached = ScoredDocument.load(path)
    except (OSError, ValueError, KeyError) as exc:
        logger.warning("cached %s is unreadable, rescoring: %s", path.name, exc)
        return True
    return cached.metadata.comparability_key() != scorer.metadata.comparability_key()


def _load_or_score(
    path: Path,
    prose_path: Path,
    scorer: HFSurprisalScorer,
    *,
    force: bool,
) -> ScoredDocument | None:
    if not _needs_scoring(path, scorer, force=force):
        return ScoredDocument.load(path)

    if not prose_path.exists():
        logger.warning(
            "%s has no text preprocessed as %s; run the prose stage first",
            prose_path.stem,
            scorer.metadata.preprocessing,
        )
        return None

    stored = StoredProse.load(prose_path)
    if stored.label != scorer.metadata.preprocessing:
        raise ValueError(
            f"{prose_path} holds text preprocessed as {stored.label!r}, but the "
            f"scorer records {scorer.metadata.preprocessing!r}"
        )
    document = scorer.score(stored.text, doc_id=str(stored.text_id))
    document.save(path)
    return document


def units_dir(scores: Path) -> Path:
    return scores / "units"


def aggregate_units(scores: Path, *, force: bool = False, shard: int = 0, n_shards: int = 1) -> int:
    """Write one table per book of surprisal per sentence, paragraph and chapter."""
    from transformers import AutoTokenizer

    settings = json.loads((scores / "manifest.json").read_text(encoding="utf-8"))["settings"]
    prose = output_dir() / "prose" / str(settings["prose_run"])
    tokenizer = AutoTokenizer.from_pretrained(
        settings["tokenizer_id"], revision=settings["model_revision"]
    )
    destination = ensure_dir(units_dir(scores))
    (destination / "manifest.json").write_text(
        json.dumps({"aggregation": AGGREGATION_VERSION, "prose_run": settings["prose_run"]}),
        encoding="utf-8",
    )

    written = 0
    paths = sorted(surprisal_dir_of(scores).glob("*.npz"))[shard::n_shards]
    for path in tqdm(paths, desc="units", unit="book"):
        target = destination / f"{path.stem}.parquet"
        if target.exists() and not force:
            continue
        document = ScoredDocument.load(path)
        stored = StoredProse.load(prose / f"{path.stem}.json")
        offsets = token_offsets(tokenizer, stored.text, document.token_ids)
        levels = {
            "sentence": list(stored.sentences),
            "paragraph": list(stored.paragraphs),
            "chapter": [(c.start, c.end) for c in stored.chapters],
        }
        tables = []
        for level, spans in levels.items():
            if spans:
                table = aggregate(
                    document.surprisal, offsets, stored.text, spans, entropy=document.entropy
                )
                table.insert(0, "level", level)
                if level == "chapter":
                    table["title"] = [c.title for c in stored.chapters]
                tables.append(table)
        pd.concat(tables, ignore_index=True).to_parquet(target, index=False)
        written += 1
    return written


SCORE_SETTINGS = (
    "model_id",
    "model_revision",
    "tokenizer_id",
    "dtype",
    "window_size",
    "context_prefix",
    "batch_size",
    "preprocessing",
    "prose_run",
    "entropy",
)


def scored_books() -> pd.DataFrame:
    """One row per book and scoring run on disk, with the run's settings and its corpus."""
    rows: list[dict[str, object]] = []
    for manifest_path in sorted((output_dir() / "scores").glob("*/manifest.json")):
        scores = manifest_path.parent
        settings = json.loads(manifest_path.read_text(encoding="utf-8"))["settings"]
        prose_manifest = output_dir() / "prose" / str(settings.get("prose_run")) / "manifest.json"
        corpus = (
            json.loads(prose_manifest.read_text(encoding="utf-8"))["settings"].get("corpus")
            if prose_manifest.exists()
            else None
        )
        units = {path.stem for path in units_dir(scores).glob("*.parquet")}
        for path in sorted(surprisal_dir_of(scores).glob("*.npz")):
            rows.append(
                {
                    "run": scores.name,
                    "text_id": int(path.stem),
                    "corpus": corpus,
                    **{key: settings.get(key) for key in SCORE_SETTINGS},
                    "has_units": path.stem in units,
                }
            )
    columns = ["run", "text_id", "corpus", *SCORE_SETTINGS, "has_units"]
    integers = dict.fromkeys(("window_size", "context_prefix", "batch_size"), "Int64")
    return pd.DataFrame(rows, columns=columns).astype(integers)
