"""Corpus -> preprocessed prose -> surprisal sequences.

Each stage writes its output to disk and skips work already done, so a run
interrupted partway through a few hundred novels resumes rather than restarts.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import pandas as pd
from tqdm import tqdm

from .config import Run, ensure_dir, output_dir, resolve_run
from .corpus import MIN_PARAGRAPH_WORDS, Corpus, GutenbergCorpus, Prose, to_prose
from .popularity import Goodreads, Popularity
from .surprisal import HFSurprisalScorer, ScoredDocument, ScoringMetadata

logger = logging.getLogger(__name__)

MIN_CHAR_RETENTION = 0.5
"""A text that loses half its characters to preprocessing is not a novel with
front matter; it is a document the rule does not suit — a play, a poetry
collection, a catalogue — and it is dropped visibly rather than quietly reshaped.

No book in this corpus falls below it under either rule, so it guards against a
document the corpus does not currently contain rather than filtering one out."""


CORPUS_SEED = 20260817
"""Seed for the corpus draw. Fixed and recorded so the sample is reproducible,
and set once here rather than defaulted at the call site."""


def _reject_mismatched_cache(
    cached: pd.DataFrame, path: Path, source: Corpus, outcomes: Popularity
) -> None:
    """Refuse a cached draw that came from somewhere else.

    The cache is keyed by filename alone, so without this a run asking for a
    different corpus is handed the previous one and never told. The labels are
    stored on every row precisely so the two can be compared; a draw written
    before they were is treated as unknown and rejected the same way.
    """
    for column, wanted in (("corpus_label", source.label), ("popularity_source", outcomes.label)):
        found = str(cached[column].iloc[0]) if column in cached.columns and len(cached) else None
        if found != wanted:
            raise ValueError(
                f"{path} holds {column}={found!r} but this run asks for {wanted!r}. "
                f"Pass force=True to draw again, or point the output directory elsewhere "
                f"so the two do not share a cache."
            )


def build_corpus(
    n_candidates: int = 2_000,
    *,
    corpus: Corpus | None = None,
    popularity: Popularity | None = None,
    seed: int = CORPUS_SEED,
    force: bool = False,
) -> pd.DataFrame:
    """Draw novels at random and attach an outcome to each.

    ``n_candidates`` is the number sampled *before* the join; against Goodreads
    roughly 60% survive it and the collapse of duplicate works.

    ``corpus`` supplies the novels and ``popularity`` the outcome; both default
    to what the report used. Nothing below this line names either of them, and
    docs/AOZORA.md says what a replacement has to provide.
    """
    source: Corpus = corpus if corpus is not None else GutenbergCorpus()
    outcomes: Popularity = popularity if popularity is not None else Goodreads()
    cache = ensure_dir(output_dir()) / "pilot_corpus.parquet"
    if cache.exists() and not force:
        cached = pd.read_parquet(cache)
        _reject_mismatched_cache(cached, cache, source, outcomes)
        logger.info("using cached corpus %s", cache)
        return cached

    sample = source.sample(n_candidates, seed=seed)
    candidates = sample.rename(columns={"text_id": "gutenberg_id"})
    logger.info("sampled %d novels from %s with seed %d", len(candidates), source.label, seed)

    matched = outcomes.attach(candidates)
    logger.info("%d of %d candidates carry an outcome", len(matched), len(candidates))
    matched["corpus_seed"] = seed
    matched["corpus_label"] = source.label
    matched["popularity_source"] = outcomes.label
    # Without this the draw cannot be repeated: the seed fixes which books are
    # taken, but only together with how many were asked for.
    matched["corpus_n_candidates"] = n_candidates

    matched.to_parquet(cache, index=False)
    return matched


def prose_run(preprocessing: str, *, date: str) -> Run:
    """The run holding text reduced by this preprocessing.

    Preprocessing depends on no model, so this is separate from the scoring run:
    one preprocessing can be scored by several models without being redone.
    """
    return resolve_run(
        "prose",
        {"preprocessing": preprocessing},
        (preprocessing,),
        date=date,
    )


def scoring_run(metadata: ScoringMetadata, *, prose_slug: str, date: str) -> Run:
    """The run holding surprisal produced under these settings.

    The settings are the scoring comparability key plus the prose directory that
    was read, so what the sequences were computed from is recoverable from the
    manifest rather than from memory.
    """
    settings: dict[str, object] = {
        "model_id": metadata.model_id,
        "model_revision": metadata.revision,
        "tokenizer_id": metadata.tokenizer_id,
        "dtype": metadata.dtype,
        "window_size": metadata.window_size,
        "context_prefix": metadata.context_prefix,
        "preprocessing": metadata.preprocessing,
        "prose_run": prose_slug,
    }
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
    return run.directory / "surprisal"


class Preprocessor(Protocol):
    """Reduces one raw Gutenberg text to the prose that will be scored."""

    @property
    def label(self) -> str:
        """Names the rule. Part of the scoring comparability key, so changing it
        forces a rescore."""

    @property
    def settings(self) -> dict[str, object]:
        """Everything else needed to reproduce the text, stored beside it."""

    def to_prose(self, raw: str) -> Prose: ...


@dataclass(frozen=True)
class ParagraphPreprocessor:
    """Blank-line paragraphs: the rule docs/GUTENBERG_REPORT.md was produced with.

    Kept beside the sentence-based rule rather than replaced by it, so the
    reported numbers remain reproducible.
    """

    min_words: int = MIN_PARAGRAPH_WORDS

    @property
    def label(self) -> str:
        return "paragraphs"

    @property
    def settings(self) -> dict[str, object]:
        return {"min_paragraph_words": self.min_words}

    def to_prose(self, raw: str) -> Prose:
        # Empty sentence ends: this rule does not find any.
        return Prose(to_prose(raw, min_words=self.min_words), ())


@dataclass(frozen=True)
class StoredProse:
    """Preprocessed text on disk, with what produced it."""

    gutenberg_id: int
    label: str
    text: str
    sentence_ends: tuple[int, ...]
    retention: float
    """Share of the raw characters kept. Below :data:`MIN_CHAR_RETENTION` the book
    is not scored: the preprocessing does not suit the document."""
    settings: dict[str, object]

    def save(self, path: Path) -> None:
        path.write_text(
            json.dumps(
                {
                    "gutenberg_id": self.gutenberg_id,
                    "label": self.label,
                    "text": self.text,
                    "sentence_ends": list(self.sentence_ends),
                    "retention": self.retention,
                    "settings": self.settings,
                }
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> StoredProse:
        record = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            gutenberg_id=int(record["gutenberg_id"]),
            label=str(record["label"]),
            text=str(record["text"]),
            sentence_ends=tuple(int(index) for index in record["sentence_ends"]),
            retention=float(record["retention"]),
            settings=dict(record["settings"]),
        )


def prepare_prose(
    corpus: pd.DataFrame,
    preprocessor: Preprocessor,
    run: Run,
    *,
    source: Corpus | None = None,
    force: bool = False,
) -> int:
    """Write the text that will be scored, one file per book. Returns how many.

    Its own stage rather than a step inside scoring, because sentence
    segmentation needs a GPU and hours over this corpus: an interrupted pass
    resumes, and scoring never re-runs it.

    ``corpus`` is the sampled table; ``source`` is what the raw text is read
    from, and must be the same collection that table was drawn from.
    """
    if run.settings.get("preprocessing") != preprocessor.label:
        raise ValueError(
            f"run {run.slug} holds {run.settings.get('preprocessing')!r} but the "
            f"preprocessor is {preprocessor.label!r}"
        )
    destination = ensure_dir(run.save().directory)
    ids = [int(str(value)) for value in corpus["gutenberg_id"]]
    pending = [
        gutenberg_id
        for gutenberg_id in ids
        if force or not (destination / f"{gutenberg_id}.json").exists()
    ]
    logger.info(
        "%d of %d books need preprocessing as %s", len(pending), len(ids), preprocessor.label
    )
    if not pending:
        return 0

    reader: Corpus = source if source is not None else GutenbergCorpus()
    texts = reader.texts(pending)
    written = 0
    starved: list[float] = []
    empty = 0
    for gutenberg_id in tqdm(pending, desc="preprocessing", unit="book"):
        raw = texts.get(gutenberg_id)
        if not raw:
            # Counted out and logged rather than standing in as an empty document.
            logger.warning("%d is not in the corpus snapshot", gutenberg_id)
            continue
        prose = preprocessor.to_prose(raw)
        retention = len(prose.text) / len(raw)
        if not prose.text:
            # Not written: an empty file caches nothing, and writing it would make
            # the next pass a no-op, so the failure below would be reported once.
            empty += 1
            continue
        if retention < MIN_CHAR_RETENTION:
            starved.append(retention)
        StoredProse(
            gutenberg_id=gutenberg_id,
            label=preprocessor.label,
            text=prose.text,
            sentence_ends=prose.sentence_ends,
            retention=retention,
            settings=preprocessor.settings,
        ).save(destination / f"{gutenberg_id}.json")
        written += 1

    _report_retention(starved, empty, written, preprocessor.label)
    return written


def _report_retention(starved: list[float], empty: int, written: int, label: str) -> None:
    """Say here, at the stage that produced it, how much text the rule kept.

    :data:`MIN_CHAR_RETENTION` is enforced at scoring time, book by book, hours
    later. Too late to learn that the rule does not fit the corpus at all.
    """
    if starved:
        logger.warning(
            "%d of %d books keep less than %.0f%% of their characters as prose under "
            "%r; they will be dropped at scoring",
            len(starved),
            written,
            100 * MIN_CHAR_RETENTION,
            label,
        )
    if empty:
        logger.warning("%d books reduced to no prose at all under %r", empty, label)
    if empty and not written:
        raise ValueError(
            f"{label!r} reduced every one of {empty} books to nothing, so there is no "
            "text to score. A rule that keeps no prose from an entire corpus is not "
            "selecting against those books; it does not fit them. The usual cause is "
            "a writing system whose words the rule cannot count, which leaves every "
            "paragraph looking like a heading — see MIN_UNIT_CHARS and "
            "docs/AOZORA.md"
        )


def score_corpus(
    corpus: pd.DataFrame,
    scorer: HFSurprisalScorer,
    run: Run,
    prose: Run,
    *,
    force: bool = False,
) -> int:
    """Score every book from its preprocessed text, caching one ``.npz`` per book.

    Returns how many books hold a sequence afterwards. Books already scored under a
    *different* model or window geometry are rescored rather than reused: pooling
    sequences across settings would compare quantities that are not on the same
    scale. The text comes from :func:`prepare_prose`, under the preprocessing the
    scorer records, so scoring cannot silently read text reduced by a different rule.
    """
    destination = ensure_dir(surprisal_dir(run.save()))
    source = prose.directory
    scored = 0
    for value in tqdm(corpus["gutenberg_id"], desc="scoring", unit="book"):
        gutenberg_id = int(str(value))
        document = _load_or_score(
            destination / f"{gutenberg_id}.npz",
            source / f"{gutenberg_id}.json",
            scorer,
            force=force,
        )
        if document is not None:
            scored += 1
    logger.info("%d of %d books hold a sequence", scored, len(corpus))
    return scored


def _needs_scoring(path: Path, scorer: HFSurprisalScorer, *, force: bool) -> bool:
    """Whether this book must be scored, rather than read from cache."""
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
            f"scorer records {scorer.metadata.preprocessing!r}; every token would "
            "be scored under a label that does not describe it"
        )
    if stored.retention < MIN_CHAR_RETENTION:
        logger.warning(
            "%d keeps only %.0f%% of its characters as prose; not scoring it",
            stored.gutenberg_id,
            100 * stored.retention,
        )
        return None

    document = scorer.score(stored.text, doc_id=str(stored.gutenberg_id))
    document.save(path)
    return document
