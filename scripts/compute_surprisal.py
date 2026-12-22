"""Draw a corpus, preprocess it, and compute surprisal; see docs/pipeline.md.

rye run python scripts/compute_surprisal.py --corpus gutenberg --model <hf id> --prose-only
rye run python scripts/compute_surprisal.py --corpus gutenberg --model <hf id> --prose-only \
    --only-matched <matches.parquet>
rye run python scripts/compute_surprisal.py --corpus gutenberg --model <hf id>
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pandas as pd
import torch

from novel_popularity import pipeline
from novel_popularity.config import today
from novel_popularity.corpus import (
    AozoraCorpus,
    AozoraLines,
    Corpus,
    GutenbergCorpus,
    GutenbergHtmlProse,
    SaTSegmenter,
    html_prose_label,
)
from novel_popularity.corpus.gutenberg import MAX_WORDS, MIN_WORDS
from novel_popularity.popularity.goodreads import MATCHED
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
    preprocessor: Callable[[str], pipeline.Preprocessor]
    """Takes the device for any model the preprocessing runs."""


CORPORA: Final[dict[str, Callable[[argparse.Namespace], CorpusSetup]]] = {
    "gutenberg": lambda args: CorpusSetup(
        GutenbergCorpus(min_words=args.min_words, max_words=args.max_words),
        html_prose_label(),
        lambda device: GutenbergHtmlProse(
            SaTSegmenter(device=device, dtype="float16" if device == "cuda" else "float32")
        ),
    ),
    "aozora": lambda _: CorpusSetup(AozoraCorpus(), AozoraLines().label, lambda _: AozoraLines()),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", choices=sorted(CORPORA), required=True)
    parser.add_argument("--model", required=True, help="Hugging Face id of a causal LM")
    parser.add_argument("--n-books", type=int, default=200)
    parser.add_argument(
        "--min-words", type=int, default=MIN_WORDS, help="Gutenberg: shortest body to draw"
    )
    parser.add_argument(
        "--max-words", type=int, default=MAX_WORDS, help="Gutenberg: longest body to draw"
    )
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--batch-size", type=int, default=1, help="windows per forward pass")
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
    parser.add_argument(
        "--entropy",
        action="store_true",
        help="also store the entropy of each predicted distribution",
    )
    parser.add_argument(
        "--preprocess-device", default="cuda", help="device for the sentence segmenter"
    )
    parser.add_argument(
        "--only-matched",
        type=Path,
        default=None,
        help="matches.parquet: keep only the drawn books matched to a Goodreads work",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    setup = CORPORA[args.corpus](args)
    source = setup.corpus
    print(f"=== corpus: {source.label}")
    corpus = pipeline.build_corpus(source, args.n_books, date=args.date, force=args.force)
    if corpus.empty:
        print("the draw is empty; nothing to score", file=sys.stderr)
        return 1
    print(f"=== drew {len(corpus)} books")

    if args.only_matched is not None:
        matches = pd.read_parquet(args.only_matched, columns=["text_id", "match"])
        matched = {int(t) for t in matches.loc[matches["match"] == MATCHED, "text_id"]}
        corpus = corpus[corpus["text_id"].astype(int).isin(matched)].reset_index(drop=True)
        print(f"=== {len(corpus)} of the drawn books are matched to Goodreads")

    shard = corpus.iloc[args.shard :: args.n_shards] if args.n_shards > 1 else corpus
    if args.n_shards > 1:
        print(f"shard {args.shard}/{args.n_shards}: {len(shard)} of {len(corpus)} books")

    label = setup.preprocessing_label
    prose = pipeline.prose_run(label, corpus=source.label, date=args.date)
    if args.prose_only:
        written = pipeline.prepare_prose(
            shard,
            setup.preprocessor(args.preprocess_device),
            prose,
            source=source,
            force=args.force,
        )
        print(f"wrote prose for {written} books into {prose.directory}")
        return 0

    scorer = HFSurprisalScorer(
        args.model,
        window_size=args.window_size,
        context_prefix=args.context_prefix,
        batch_size=args.batch_size,
        dtype=getattr(torch, args.dtype),
        preprocessing=label,
        entropy=args.entropy,
    )
    run = pipeline.scoring_run(scorer.metadata, prose_slug=prose.slug, date=args.date)
    print(f"=== run: {run.directory}\n=== prose: {prose.directory}")

    scored = pipeline.score_corpus(shard, scorer, run, prose, force=args.force)
    print(f"=== {scored} of {len(shard)} books hold a sequence in {pipeline.surprisal_dir(run)}")
    return 0 if scored else 1


if __name__ == "__main__":
    raise SystemExit(main())
