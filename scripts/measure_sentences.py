"""Measure the selected sentences of every matched book (docs/research-plan.md).

Writes one table per book to outputs/sentence_measures/<run>/<text_id>.parquet; a book
already written is skipped, so an interrupted run resumes where it stopped.

rye run python scripts/measure_sentences.py --matches <matches.parquet> --prose-run <slug> \
    --min-words <n> --max-words <n> --model <HF id> --context-tokens <L> --n-sentences <m> \
    --n-continuations <K> --max-new-tokens <T_max> --embedder <HF id> \
    --embedder-max-length <n> --batch-size <n> --seed <seed>
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from novel_popularity.config import ensure_dir, output_dir, resolve_run, today
from novel_popularity.corpus import SaTSegmenter
from novel_popularity.measures import (
    HFMeanPoolingEmbedder,
    first_sentence,
    first_with_full_context,
    measure_sentences,
    positions,
    sample_continuations,
    sample_seed,
    select_evenly,
    semantic_measures,
    sentence_token_ranges,
)
from novel_popularity.pipeline import StoredProse
from novel_popularity.popularity.goodreads import MATCHED
from novel_popularity.surprisal import LoadedLM, load_causal_lm, resolve_revision

logger = logging.getLogger(__name__)


def books_to_measure(matches: Path, min_words: int, max_words: int) -> list[int]:
    table = pd.read_parquet(matches, columns=["text_id", "match", "n_words"])
    chosen = table[(table["match"] == MATCHED) & table["n_words"].between(min_words, max_words)]
    return sorted(int(t) for t in chosen["text_id"])


def continuations(
    lm: LoadedLM,
    context: torch.Tensor,
    *,
    n_samples: int,
    max_new_tokens: int,
    seed: int,
    device: torch.device,
) -> list[str]:
    generator = torch.Generator(device=device).manual_seed(seed)
    drawn = sample_continuations(
        lm.model,
        context.to(device),
        n_samples=n_samples,
        max_new_tokens=max_new_tokens,
        generator=generator,
    ).cpu()
    eos = lm.tokenizer.eos_token_id
    texts = []
    for row in drawn.tolist():
        if eos is not None and eos in row:
            row = row[: row.index(eos)]
        texts.append(str(lm.tokenizer.decode(row)))
    return texts


def measure_book(
    stored: StoredProse,
    lm: LoadedLM,
    segmenter: SaTSegmenter,
    embedder: HFMeanPoolingEmbedder,
    args: argparse.Namespace,
    device: torch.device,
) -> pd.DataFrame | None:
    encoded = lm.tokenizer(stored.text, add_special_tokens=False, return_offsets_mapping=True)
    token_ids = np.asarray(encoded["input_ids"], dtype=np.int32)
    offsets = np.asarray(encoded["offset_mapping"], dtype=np.int64).reshape(-1, 2)
    spans = list(stored.sentences)
    ranges = sentence_token_ranges(offsets, spans)
    first = first_with_full_context(ranges, args.context_tokens)
    if first >= len(spans):
        logger.warning("%d has no sentence after %d tokens", stored.text_id, args.context_tokens)
        return None
    selected = [
        i for i in select_evenly(first, len(spans), args.n_sentences) if ranges[i, 1] > ranges[i, 0]
    ]
    token = measure_sentences(
        lm.model,
        token_ids,
        ranges,
        selected,
        context_tokens=args.context_tokens,
        batch_size=args.batch_size,
        device=device,
    )
    ids = torch.from_numpy(token_ids.astype(np.int64))
    rows = []
    for i, measures in zip(selected, token, strict=True):
        start, end = spans[i]
        context = ids[ranges[i, 0] - args.context_tokens : ranges[i, 0]]
        drawn = continuations(
            lm,
            context,
            n_samples=args.n_continuations,
            max_new_tokens=args.max_new_tokens,
            seed=sample_seed(args.seed, stored.text_id, int(i)),
            device=device,
        )
        cut = [first_sentence(text, segmenter) for text in drawn]
        embedded = embedder([stored.text[start:end], *cut])
        semantic = semantic_measures(embedded[:1], embedded[1:])
        rows.append(
            {
                "sentence": int(i),
                "start": start,
                "end": end,
                "n_tokens": measures.n_tokens,
                "s_tok": measures.s_tok,
                "h_tok": measures.h_tok,
                "u": measures.u,
                "s_sem": semantic.s_sem,
                "h_sem": semantic.h_sem,
                "continuations": cut,
            }
        )
    table = pd.DataFrame(rows)
    table["tau"] = positions(spans, np.asarray(selected, dtype=np.int64), first, len(stored.text))
    table["text_chars"] = len(stored.text)
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches", type=Path, required=True)
    parser.add_argument("--prose-run", required=True, help="directory name under outputs/prose")
    parser.add_argument("--min-words", type=int, required=True, help="W_min")
    parser.add_argument("--max-words", type=int, required=True, help="W_max")
    parser.add_argument("--model", required=True, help="p_theta")
    parser.add_argument("--revision", default="main", help="resolved to a commit and recorded")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], required=True)
    parser.add_argument("--context-tokens", type=int, required=True, help="L")
    parser.add_argument("--n-sentences", type=int, required=True, help="m")
    parser.add_argument("--n-continuations", type=int, required=True, help="K")
    parser.add_argument("--max-new-tokens", type=int, required=True, help="T_max")
    parser.add_argument("--embedder", required=True, help="e, mean-pooled")
    parser.add_argument("--embedder-revision", default="main")
    parser.add_argument("--embedder-max-length", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=None, help="measure only the first n books")
    parser.add_argument("--date", default=today())
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.n_continuations < 2:
        parser.error("--n-continuations must be at least 2 for the semantic entropy")
    device = torch.device(args.device)
    lm = load_causal_lm(
        args.model, revision=args.revision, device=args.device, dtype=getattr(torch, args.dtype)
    )
    embedder_revision = resolve_revision(args.embedder, args.embedder_revision)
    embedder = HFMeanPoolingEmbedder(
        args.embedder,
        revision=embedder_revision,
        device=args.device,
        batch_size=args.n_continuations + 1,
        max_length=args.embedder_max_length,
    )
    segmenter = SaTSegmenter(device=args.device)

    settings: dict[str, object] = {
        "matches": str(args.matches),
        "prose_run": args.prose_run,
        "min_words": args.min_words,
        "max_words": args.max_words,
        "model_id": args.model,
        "model_revision": lm.revision,
        "tokenizer_id": args.model,
        "dtype": args.dtype,
        "context_tokens": args.context_tokens,
        "n_sentences": args.n_sentences,
        "n_continuations": args.n_continuations,
        "max_new_tokens": args.max_new_tokens,
        "sampling": "ancestral, temperature 1",
        "embedder": args.embedder,
        "embedder_revision": embedder_revision,
        "embedder_pooling": "mean",
        "embedder_max_length": args.embedder_max_length,
        "segmentation": segmenter.settings,
        "seed": args.seed,
    }
    run = resolve_run(
        "sentence_measures",
        settings,
        (
            args.model.split("/")[-1],
            f"L{args.context_tokens}-m{args.n_sentences}-K{args.n_continuations}",
        ),
        date=args.date,
    ).save()
    destination = ensure_dir(run.directory)
    prose = output_dir() / "prose" / args.prose_run

    books = books_to_measure(args.matches, args.min_words, args.max_words)[: args.limit]
    pending = [t for t in books if not (destination / f"{t}.parquet").exists()]
    logger.info("%d of %d books to measure into %s", len(pending), len(books), destination)
    for text_id in tqdm(pending, desc="measuring", unit="book"):
        path = prose / f"{text_id}.json"
        if not path.exists():
            logger.warning("%d has no preprocessed text in %s", text_id, prose)
            continue
        table = measure_book(StoredProse.load(path), lm, segmenter, embedder, args, device)
        if table is not None:
            # Renamed into place, so a book cut off mid-write is measured again on resume.
            partial = destination / f"{text_id}.parquet.partial"
            table.to_parquet(partial, index=False)
            partial.replace(destination / f"{text_id}.parquet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
