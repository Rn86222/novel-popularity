"""Measure the selected sentences of every matched book (docs/research-plan.md).

Writes one table per book to outputs/sentence_measures/<run>/<text_id>.parquet; a book
already written is skipped, so an interrupted run resumes where it stopped.

rye run python scripts/measure_sentences.py --matches <matches.parquet> \
    --prose-run <slug> [<slug> ...] --min-words <n> --max-words <n> --model <HF id> \
    --dtype <dtype> --context-tokens <L> --n-sentences <m> \
    --n-continuations <K> --max-new-tokens <T_max> --embedder <HF id> --batch-size <n> \
    --seed <seed>
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

# The sampling cache grows a little at every step; fixed-size blocks fragment under that and
# reserve far more memory than is in use.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import StaticCache

from novel_popularity.config import ensure_dir, output_dir, resolve_run, today
from novel_popularity.corpus import SaTSegmenter
from novel_popularity.measures import (
    SentenceEmbedder,
    TokenMeasures,
    first_sentences,
    first_with_full_context,
    measure_and_sample,
    paragraph_finished,
    positions,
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


class StageTimer:
    """Seconds spent in each stage, for choosing m and K from measured time."""

    def __init__(self) -> None:
        self.totals: dict[str, float] = {}
        self._last = time.perf_counter()

    def lap(self, stage: str) -> None:
        now = time.perf_counter()
        self.totals[stage] = round(self.totals.get(stage, 0.0) + now - self._last, 1)
        self._last = now


def one_preprocessing(runs: list[Path]) -> str:
    """The preprocessing shared by ``runs``; refuses runs that differ."""
    labels = {
        json.loads((run / "manifest.json").read_text(encoding="utf-8"))["settings"]["preprocessing"]
        for run in runs
    }
    if len(labels) != 1:
        raise ValueError(f"the prose runs hold different preprocessing: {sorted(labels)}")
    return str(labels.pop())


def token_row(sentence: int, span: tuple[int, int], token: TokenMeasures) -> dict[str, object]:
    return {
        "sentence": int(sentence),
        "start": span[0],
        "end": span[1],
        "n_tokens": token.n_tokens,
        "s_tok": token.s_tok,
        "h_tok": token.h_tok,
        "u": token.u,
    }


def decode(lm: LoadedLM, row: list[int]) -> str:
    """The text of a sampled continuation, up to the end-of-text token if it drew one."""
    eos = lm.tokenizer.eos_token_id
    if eos is not None and eos in row:
        row = row[: row.index(eos)]
    return str(lm.tokenizer.decode(row))


def is_done(lm: LoadedLM, row: list[int]) -> bool:
    eos = lm.tokenizer.eos_token_id
    return (eos is not None and eos in row) or paragraph_finished(decode(lm, row))


def measure_book(
    stored: StoredProse,
    lm: LoadedLM,
    segmenter: SaTSegmenter | None,
    embedder: SentenceEmbedder | None,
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
    max_positions = int(lm.model.config.max_position_embeddings)
    room = max_positions - args.context_tokens
    lengths = ranges[:, 1] - ranges[:, 0]
    chosen = select_evenly(first, len(spans), args.n_sentences)
    too_long = [int(i) for i in chosen if lengths[i] > room]
    if too_long:
        logger.warning(
            "%d: %d sentences longer than the %d tokens left after the context are not measured",
            stored.text_id,
            len(too_long),
            room,
        )
    selected = [int(i) for i in chosen if 0 < lengths[i] <= room]
    rows: list[dict[str, object]] = []
    timer = StageTimer()
    for batch_start in tqdm(
        range(0, len(selected), args.batch_size),
        desc=f"{stored.text_id}",
        unit="batch",
        leave=False,
    ):
        batch = selected[batch_start : batch_start + args.batch_size]
        results = measure_and_sample(
            lm.model,
            token_ids,
            ranges,
            batch,
            context_tokens=args.context_tokens,
            n_samples=args.n_continuations,
            max_new_tokens=args.max_new_tokens,
            new_cache=lambda: StaticCache(config=lm.model.config, max_cache_len=max_positions),
            generators=[
                torch.Generator(device=device).manual_seed(
                    sample_seed(args.seed, stored.text_id, int(i), k)
                )
                for i in batch
                for k in range(args.n_continuations)
            ],
            is_done=lambda row: is_done(lm, row),
            device=device,
        )
        timer.lap("lm")
        k = args.n_continuations
        if segmenter is None or embedder is None:
            rows.extend(
                token_row(i, spans[i], result.token)
                for i, result in zip(batch, results, strict=True)
            )
            continue
        cut = first_sentences(
            [decode(lm, row) for result in results for row in result.continuations], segmenter
        )
        timer.lap("sat")
        sentences = [stored.text[spans[i][0] : spans[i][1]] for i in batch]
        embedded = embedder([*sentences, *cut])
        timer.lap("embed")
        for n, (i, result) in enumerate(zip(batch, results, strict=True)):
            start, end = spans[i]
            samples = embedded[len(batch) + n * k : len(batch) + (n + 1) * k]
            semantic = semantic_measures(embedded[n : n + 1], samples)
            rows.append(
                {
                    **token_row(i, (start, end), result.token),
                    "s_sem": semantic.s_sem,
                    "h_sem": semantic.h_sem,
                    "continuations": cut[n * k : (n + 1) * k],
                }
            )
    logger.info("%d: %d sentences, seconds by stage %s", stored.text_id, len(rows), timer.totals)
    table = pd.DataFrame(rows)
    table["tau"] = positions(spans, np.asarray(selected, dtype=np.int64), first, len(stored.text))
    table["text_chars"] = len(stored.text)
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches", type=Path, required=True)
    parser.add_argument(
        "--prose-run",
        nargs="+",
        required=True,
        help="directories under outputs/prose, all with one preprocessing",
    )
    parser.add_argument("--min-words", type=int, required=True, help="W_min")
    parser.add_argument("--max-words", type=int, required=True, help="W_max")
    parser.add_argument("--model", required=True, help="p_theta")
    parser.add_argument("--revision", default="main", help="resolved to a commit and recorded")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], required=True)
    parser.add_argument("--context-tokens", type=int, required=True, help="L")
    parser.add_argument("--n-sentences", type=int, required=True, help="m")
    parser.add_argument(
        "--n-continuations", type=int, required=True, help="K; 0 measures only S_tok, H_tok, U"
    )
    parser.add_argument("--max-new-tokens", type=int, default=None, help="T_max")
    parser.add_argument("--embedder", default=None, help="e, a Sentence Transformers model")
    parser.add_argument("--embedder-revision", default="main")
    parser.add_argument(
        "--batch-size", type=int, required=True, help="sentences read and sampled together"
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=None, help="measure only the first n books")
    parser.add_argument(
        "--text-ids", type=int, nargs="+", default=None, help="measure only these books"
    )
    parser.add_argument("--date", default=today())
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    sampling = args.n_continuations > 0
    if args.n_continuations == 1:
        parser.error("--n-continuations must be 0, or at least 2 for the semantic entropy")
    if sampling and (args.embedder is None or args.max_new_tokens is None):
        parser.error("sampling continuations needs --embedder and --max-new-tokens")
    prose = [output_dir() / "prose" / run for run in args.prose_run]
    preprocessing = one_preprocessing(prose)
    device = torch.device(args.device)
    lm = load_causal_lm(
        args.model, revision=args.revision, device=args.device, dtype=getattr(torch, args.dtype)
    )
    max_positions = int(lm.model.config.max_position_embeddings)
    if sampling and args.context_tokens + args.max_new_tokens > max_positions:
        parser.error(
            f"--context-tokens plus --max-new-tokens exceeds the model's {max_positions} positions"
        )
    embedder = (
        SentenceEmbedder(
            args.embedder,
            revision=resolve_revision(args.embedder, args.embedder_revision),
            device=args.device,
            batch_size=args.n_continuations + 1,
        )
        if sampling
        else None
    )
    segmenter = SaTSegmenter(device=args.device) if sampling else None

    settings: dict[str, object] = {
        "matches": str(args.matches),
        "prose_runs": sorted(args.prose_run),
        "preprocessing": preprocessing,
        "min_words": args.min_words,
        "max_words": args.max_words,
        "model_id": args.model,
        "model_revision": lm.revision,
        "tokenizer_id": args.model,
        "dtype": args.dtype,
        "context_tokens": args.context_tokens,
        "n_sentences": args.n_sentences,
        "n_continuations": args.n_continuations,
        "seed": args.seed,
    }
    if embedder is not None and segmenter is not None:
        settings |= {
            "max_new_tokens": args.max_new_tokens,
            "sampling": "ancestral, temperature 1",
            "sample_seeds": "one generator per sample, from (seed, text_id, sentence, sample)",
            **embedder.settings,
            "segmentation": segmenter.settings,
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

    books = books_to_measure(args.matches, args.min_words, args.max_words)
    if args.text_ids is not None:
        outside = sorted(set(args.text_ids) - set(books))
        if outside:
            parser.error(f"not matched or outside the word range: {outside}")
        books = sorted(args.text_ids)
    books = books[: args.limit]
    pending = [t for t in books if not (destination / f"{t}.parquet").exists()]
    logger.info("%d of %d books to measure into %s", len(pending), len(books), destination)
    for text_id in tqdm(pending, desc="measuring", unit="book"):
        path = next(
            (d / f"{text_id}.json" for d in prose if (d / f"{text_id}.json").exists()), None
        )
        if path is None:
            logger.warning("%d has no preprocessed text in %s", text_id, args.prose_run)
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
