"""Compute surprisal sequences: corpus, prose, surprisal.

    rye run python scripts/compute_surprisal.py --corpus gutenberg --model <hf id> --n-books 200

Every stage caches to disk, so a run interrupted partway through a few hundred
novels resumes rather than restarts. The output is one ``.npz`` per book under
``outputs/scores/<run>/surprisal/``.

Run with ``--prose-only`` first, then without it. Both stages split across devices
with a distinct ``--shard`` per GPU. Gutenberg is segmented with SaT, which needs a
GPU; 青空文庫 is split on its own line breaks.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

from novel_popularity import pipeline
from novel_popularity.config import today
from novel_popularity.corpus import AozoraCorpus, AozoraLines, Corpus, GutenbergCorpus, SaTSegmenter
from novel_popularity.corpus.sentences import segmentation_label
from novel_popularity.surprisal import (
    DEFAULT_CONTEXT_PREFIX,
    DEFAULT_WINDOW_SIZE,
    HFSurprisalScorer,
)


@dataclass(frozen=True)
class CorpusSetup:
    corpus: Corpus
    preprocessing_label: str
    """Resolved without building the preprocessor: scoring needs the label only."""
    preprocessor: Callable[[], pipeline.Preprocessor]


CORPORA: Final[dict[str, Callable[[], CorpusSetup]]] = {
    "gutenberg": lambda: CorpusSetup(GutenbergCorpus(), segmentation_label(), SaTSegmenter),
    "aozora": lambda: CorpusSetup(AozoraCorpus(), AozoraLines().label, AozoraLines),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", choices=sorted(CORPORA), required=True)
    parser.add_argument("--model", required=True, help="Hugging Face id of a causal LM")
    parser.add_argument("--n-books", type=int, default=200)
    parser.add_argument("--window-size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument(
        "--context-prefix",
        type=int,
        default=DEFAULT_CONTEXT_PREFIX,
        help="tokens of context guaranteed before every scored token",
    )
    parser.add_argument(
        "--date",
        default=today(),
        help="dates a new run directory; ignored when a run with these settings "
        "already exists, which is what lets an interrupted pass resume into it",
    )
    parser.add_argument("--force", action="store_true", help="ignore all caches")
    parser.add_argument("--shard", type=int, default=0, help="index of this shard")
    parser.add_argument("--n-shards", type=int, default=1)
    parser.add_argument(
        "--prose-only", action="store_true", help="write the preprocessed text and exit"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    setup = CORPORA[args.corpus]()
    source = setup.corpus
    print(f"=== corpus: {source.label}")
    corpus = pipeline.build_corpus(source, args.n_books, date=args.date, force=args.force)
    if corpus.empty:
        print("the draw is empty; nothing to score", file=sys.stderr)
        return 1
    print(f"=== drew {len(corpus)} books")

    shard = corpus.iloc[args.shard :: args.n_shards] if args.n_shards > 1 else corpus
    if args.n_shards > 1:
        print(f"shard {args.shard}/{args.n_shards}: {len(shard)} of {len(corpus)} books")

    label = setup.preprocessing_label
    prose = pipeline.prose_run(label, corpus=source.label, date=args.date)
    if args.prose_only:
        written = pipeline.prepare_prose(
            shard, setup.preprocessor(), prose, source=source, force=args.force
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

    scored = pipeline.score_corpus(shard, scorer, run, prose, force=args.force)
    print(f"=== {scored} of {len(shard)} books hold a sequence in {pipeline.surprisal_dir(run)}")
    return 0 if scored else 1


if __name__ == "__main__":
    raise SystemExit(main())
