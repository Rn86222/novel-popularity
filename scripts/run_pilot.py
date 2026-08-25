"""Build the feature table: corpus, prose, surprisal, features.

    rye run python scripts/run_pilot.py --n-books 200

Every stage caches to disk, so a run interrupted partway through a few hundred
novels resumes rather than restarts. The output is
``outputs/pilot_features.parquet``, which is what ``scripts/run_power.py`` reads
to produce the report in docs/GUTENBERG_REPORT.md.

Two stages need a GPU and both split across devices: run with ``--prose-only``,
then with ``--score-only``, each with a distinct ``--shard`` per device, then once
more with ``--n-shards 1`` to assemble the table.

``--preprocessing sentences``, the default, segments with SaT and decides
paragraph breaks from sentence ends. ``paragraphs`` is the blank-line rule, kept
because it is what earlier runs used. The two write to separate directories and
are never pooled: the label is part of the scoring comparability key.
"""

from __future__ import annotations

import argparse
import logging
import sys
from importlib import import_module
from typing import cast

import pandas as pd

from novel_popularity import pipeline
from novel_popularity.config import today
from novel_popularity.corpus import Corpus, GutenbergCorpus, SaTSegmenter
from novel_popularity.corpus.sentences import segmentation_label
from novel_popularity.features import FeatureSettings
from novel_popularity.popularity import Goodreads, Popularity
from novel_popularity.surprisal import (
    DEFAULT_CONTEXT_PREFIX,
    DEFAULT_WINDOW_SIZE,
    HFSurprisalScorer,
)

DEFAULT_MODEL = "Qwen/Qwen3-1.7B-Base"

PREPROCESSING = ("paragraphs", "sentences")


def _import(path: str) -> object:
    """Build the object named by ``module:attribute``, calling it if it is a class."""
    module_name, _, attribute = path.partition(":")
    if not attribute:
        raise SystemExit(f"expected module:attribute, got {path!r}")
    try:
        obj = getattr(import_module(module_name), attribute)
    except (ImportError, AttributeError) as exc:
        raise SystemExit(f"cannot load {path!r}: {exc}") from exc
    return obj() if isinstance(obj, type) else obj


def _missing(obj: object, members: tuple[str, ...]) -> list[str]:
    return [name for name in members if not hasattr(obj, name)]


def load_corpus(path: str) -> Corpus:
    """A substitute source of novels, named on the command line.

    Checked here rather than left to fail later, but only for the presence of
    each member: a wrong signature still reaches the call that uses it.
    docs/AOZORA.md says what a corpus has to provide.
    """
    obj = _import(path)
    if absent := _missing(obj, ("label", "sample", "texts")):
        raise SystemExit(f"{path!r} is not a Corpus: no {', '.join(absent)}")
    return cast(Corpus, obj)


def load_popularity(path: str) -> Popularity:
    """A substitute source of the outcome, named on the command line.

    Presence only, as with :func:`load_corpus`.
    """
    obj = _import(path)
    if absent := _missing(obj, ("label", "attach")):
        raise SystemExit(f"{path!r} is not a Popularity: no {', '.join(absent)}")
    return cast(Popularity, obj)


def load_preprocessor(path: str) -> pipeline.Preprocessor:
    """A substitute preprocessing rule, named on the command line.

    Constructed in every stage that runs, so an expensive constructor is paid more
    than once; the two built-in rules go through --preprocessing instead, which
    resolves the label without building anything.
    """
    obj = _import(path)
    if absent := _missing(obj, ("label", "settings", "to_prose")):
        raise SystemExit(f"{path!r} is not a Preprocessor: no {', '.join(absent)}")
    return cast(pipeline.Preprocessor, obj)


def preprocessing_label(name: str) -> str:
    """The label the text is stored under, and the scorer records.

    Resolved without loading the segmenter: the scoring stage needs the label but
    not the model.
    """
    return "paragraphs" if name == "paragraphs" else segmentation_label()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--corpus",
        metavar="module:attribute",
        help="where the novels come from, as an import path; defaults to the pinned "
        "Gutenberg snapshot. Must satisfy novel_popularity.corpus.Corpus",
    )
    parser.add_argument(
        "--popularity",
        metavar="module:attribute",
        help="where the outcome comes from, as an import path; defaults to Goodreads. "
        "Must satisfy novel_popularity.popularity.Popularity",
    )
    parser.add_argument(
        "--preprocessor",
        metavar="module:attribute",
        help="a substitute preprocessing rule, as an import path; overrides "
        "--preprocessing. Must satisfy novel_popularity.pipeline.Preprocessor",
    )
    parser.add_argument(
        "--scales",
        type=int,
        nargs="+",
        default=list(FeatureSettings().scales),
        metavar="TOKENS",
        help="window widths for the multiscale features, in tokens. The largest "
        "decides how long a book must be to be measured at all; every value here "
        "was calibrated on English and spans less text in a language that writes "
        "more per token",
    )
    parser.add_argument(
        "--leading-trim",
        type=int,
        default=FeatureSettings().leading_trim,
        help="scored tokens dropped from the head of every book: front matter plus "
        "one window. Measure the front matter of a new corpus before keeping this",
    )
    parser.add_argument("--n-books", type=int, default=200)
    parser.add_argument("--window-size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument(
        "--context-prefix",
        type=int,
        default=DEFAULT_CONTEXT_PREFIX,
        help="tokens of context guaranteed before every scored token",
    )
    parser.add_argument(
        "--preprocessing",
        choices=PREPROCESSING,
        default="sentences",
        help="how the text is reduced to prose before scoring; the two are stored "
        "separately and never pooled. paragraphs is the blank-line rule, kept "
        "because it is inverted for most of this corpus and superseded",
    )
    parser.add_argument(
        "--date",
        default=today(),
        help="dates a new run directory; ignored when a run with these settings "
        "already exists, which is what lets an interrupted pass resume into it",
    )
    parser.add_argument("--force", action="store_true", help="ignore all caches")
    parser.add_argument(
        "--shard",
        type=int,
        default=0,
        help="index of this shard; scoring is split across shards so several GPUs "
        "can work on one corpus. Each writes its own .npz files, so there is no "
        "contention",
    )
    parser.add_argument("--n-shards", type=int, default=1)
    parser.add_argument(
        "--prose-only",
        action="store_true",
        help="write the preprocessed text and exit; needs a GPU for --preprocessing sentences",
    )
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="score and exit without building the table; use for shard workers, "
        "then run once with --n-shards 1 to assemble the complete set",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 50)

    # Built once and used by whichever stage this invocation runs. build_corpus
    # refuses a cached draw whose labels disagree, so a second run that forgets
    # a flag stops rather than silently reusing the previous corpus.
    source = load_corpus(args.corpus) if args.corpus else GutenbergCorpus()
    outcomes = load_popularity(args.popularity) if args.popularity else Goodreads()
    print(f"=== corpus: {source.label}\n=== popularity: {outcomes.label}")

    corpus = pipeline.build_corpus(
        args.n_books, corpus=source, popularity=outcomes, force=args.force
    )
    if corpus.empty:
        print("no books carry an outcome; nothing to score", file=sys.stderr)
        return 1
    print(f"=== {len(corpus)} books carry an outcome")

    shard = corpus.iloc[args.shard :: args.n_shards] if args.n_shards > 1 else corpus
    if args.n_shards > 1:
        print(f"shard {args.shard}/{args.n_shards}: {len(shard)} of {len(corpus)} books")

    custom = load_preprocessor(args.preprocessor) if args.preprocessor else None
    label = custom.label if custom else preprocessing_label(args.preprocessing)
    prose = pipeline.prose_run(label, date=args.date)
    if args.prose_only:
        preprocessor: pipeline.Preprocessor = custom or (
            pipeline.ParagraphPreprocessor()
            if args.preprocessing == "paragraphs"
            else SaTSegmenter()
        )
        written = pipeline.prepare_prose(
            shard, preprocessor, prose, source=source, force=args.force
        )
        print(f"wrote prose for {written} books into {prose.directory}")
        return 0

    scorer = HFSurprisalScorer(
        args.model,
        window_size=args.window_size,
        context_prefix=args.context_prefix,
        preprocessing=label,
    )
    run = pipeline.scoring_run(scorer.metadata, prose_slug=prose.slug, date=args.date)
    print(f"=== run: {run.directory}\n=== prose: {prose.directory}")

    settings = FeatureSettings(scales=tuple(args.scales), leading_trim=args.leading_trim)
    print(f"=== features: {settings.as_columns()}")
    if settings != FeatureSettings():
        print(
            f"=== a book now needs {settings.required_tokens} scored tokens, and these "
            "features do not pool with the report's",
            file=sys.stderr,
        )
    features = pipeline.score_corpus(shard, scorer, run, prose, force=args.force, settings=settings)
    if args.score_only:
        print(f"scored {len(features)} books; exiting before the table as requested")
        return 0
    if features.empty:
        print("no books produced features", file=sys.stderr)
        return 1

    path = pipeline.save_features(features, run)
    print(f"\n=== scored {len(features)} books with {args.model}")
    print(
        features[
            [
                "title",
                "n_tokens",
                "mean",
                "dfa_alpha",
                "dfa_crossover_excess",
                "cwt_mix_dispersion",
            ]
        ]
        .head(10)
        .to_string(index=False)
    )
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
