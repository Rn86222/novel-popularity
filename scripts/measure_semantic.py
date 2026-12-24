"""S_sem and H_sem of the selected sentences of every matched book (docs/research-plan.md).

The token quantities come from scripts/compute_surprisal.py --entropy instead. Writes one
table per book to outputs/semantic_measures/<run>/<text_id>.parquet; a book already written
is skipped, so an interrupted run resumes where it stopped.

rye run python scripts/measure_semantic.py --matches <matches.parquet> \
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
import numpy.typing as npt
import pandas as pd
import torch
from tqdm import tqdm
from transformers import StaticCache

from novel_popularity.config import ensure_dir, output_dir, resolve_run, today
from novel_popularity.corpus import SaTSegmenter
from novel_popularity.measures import (
    SentenceEmbedder,
    can_share_context,
    first_sentences,
    first_with_full_context,
    paragraph_finished,
    paragraph_of,
    sample_continuations,
    sample_in_windows,
    sample_seed,
    sample_sharing_context,
    select_evenly,
    semantic_measures,
    sentence_token_ranges,
    similarity,
    window_of,
    word_positions,
)
from novel_popularity.pipeline import StoredProse
from novel_popularity.popularity.goodreads import MATCHED
from novel_popularity.surprisal import LoadedLM, load_causal_lm, resolve_revision

logger = logging.getLogger(__name__)

EMBED_TOGETHER = 256
"""Texts the embedder reads at once; the longest of them sets the padding of all."""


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


def decode(lm: LoadedLM, row: list[int]) -> str:
    """The text of a sampled continuation, up to the end-of-text token if it drew one."""
    eos = lm.tokenizer.eos_token_id
    if eos is not None and eos in row:
        row = row[: row.index(eos)]
    return str(lm.tokenizer.decode(row))


def ending_tokens(lm: LoadedLM) -> frozenset[int]:
    """The only tokens that can finish a continuation: end of text, and those with a newline."""
    ids = range(len(lm.tokenizer))
    return frozenset(i for i in ids if i == lm.tokenizer.eos_token_id or "\n" in decode(lm, [i]))


def is_done(lm: LoadedLM, ending: frozenset[int], row: list[int]) -> bool:
    if row[-1] not in ending:
        return False
    return row[-1] == lm.tokenizer.eos_token_id or paragraph_finished(decode(lm, row))


def sample_batch(
    lm: LoadedLM,
    ending: frozenset[int],
    token_ids: npt.NDArray[np.int32],
    starts: list[int],
    seeds: list[int],
    n_samples: int,
    args: argparse.Namespace,
    device: torch.device,
) -> list[list[list[int]]]:
    """Sharing each context between its samples where the model allows it, which is faster."""

    def done(row: list[int]) -> bool:
        return is_done(lm, ending, row)

    if args.window_tokens is not None:
        return sample_in_windows(
            lm.model,
            token_ids,
            starts,
            context_tokens=args.context_tokens,
            window_tokens=args.window_tokens,
            n_samples=n_samples,
            max_new_tokens=args.max_new_tokens,
            seeds=seeds,
            is_done=done,
            device=device,
        )
    if can_share_context(lm.model):
        return sample_sharing_context(
            lm.model,
            token_ids,
            starts,
            context_tokens=args.context_tokens,
            n_samples=n_samples,
            max_new_tokens=args.max_new_tokens,
            seeds=seeds,
            is_done=done,
            device=device,
        )
    cache_length = args.context_tokens + args.max_new_tokens
    return sample_continuations(
        lm.model,
        token_ids,
        starts,
        context_tokens=args.context_tokens,
        n_samples=n_samples,
        max_new_tokens=args.max_new_tokens,
        new_cache=lambda: StaticCache(config=lm.model.config, max_cache_len=cache_length),
        generators=[torch.Generator(device=device).manual_seed(seed) for seed in seeds],
        is_done=done,
        device=device,
    )


def sample_within_memory(
    lm: LoadedLM,
    ending: frozenset[int],
    token_ids: npt.NDArray[np.int32],
    starts: list[int],
    seeds: list[int],
    n_samples: int,
    args: argparse.Namespace,
    device: torch.device,
) -> list[list[list[int]]]:
    """:func:`sample_batch`, in halves when another job on the GPU leaves too little memory."""
    try:
        return sample_batch(lm, ending, token_ids, starts, seeds, n_samples, args, device)
    except torch.OutOfMemoryError:
        if len(starts) == 1:
            raise
        logger.warning("out of memory with %d sentences; trying halves", len(starts))
    # Outside the handler, whose traceback keeps the failed batch's tensors alive.
    torch.cuda.empty_cache()
    half = len(starts) // 2
    cut = half * n_samples
    parts = ((starts[:half], seeds[:cut]), (starts[half:], seeds[cut:]))
    return [
        drawn
        for part, part_seeds in parts
        for drawn in sample_within_memory(
            lm, ending, token_ids, part, part_seeds, n_samples, args, device
        )
    ]


def batches(
    selected: list[int], starts: list[int], n_samples: int, args: argparse.Namespace
) -> list[list[int]]:
    """The sentences sampled together: ``--batch-size`` of them, or whole windows of sentences
    whose samples, padded to the fullest window, number at most ``--batch-size``."""
    if args.window_tokens is None:
        return [
            selected[at : at + args.batch_size] for at in range(0, len(selected), args.batch_size)
        ]
    windows: dict[int, list[int]] = {}
    for i, window in zip(
        selected, window_of(starts, args.context_tokens, args.window_tokens).tolist(), strict=True
    ):
        windows.setdefault(window, []).append(i)
    # Windows of similar size together, the fullest first, so little is padded.
    together: list[list[list[int]]] = []
    for window_sentences in sorted(windows.values(), key=len, reverse=True):
        if together:
            padded = len(together[-1][0]) * (len(together[-1]) + 1) * n_samples
            if padded <= args.batch_size:
                together[-1].append(window_sentences)
                continue
        together.append([window_sentences])
    return [sorted(i for window in group for i in window) for group in together]


def measure_book(
    stored: StoredProse,
    lm: LoadedLM,
    ending: frozenset[int],
    segmenter: SaTSegmenter,
    embedder: SentenceEmbedder,
    args: argparse.Namespace,
    device: torch.device,
    earlier: dict[int, list[str]],
) -> pd.DataFrame | None:
    """``earlier`` holds the first continuations of each sentence, when an earlier run drew them."""
    encoded = lm.tokenizer(stored.text, add_special_tokens=False, return_offsets_mapping=True)
    token_ids = np.asarray(encoded["input_ids"], dtype=np.int32)
    offsets = np.asarray(encoded["offset_mapping"], dtype=np.int64).reshape(-1, 2)
    spans = list(stored.sentences)
    ranges = sentence_token_ranges(offsets, spans)
    first = first_with_full_context(ranges[:, 0], args.context_tokens)
    if first >= len(spans):
        logger.warning("%d has no sentence after %d tokens", stored.text_id, args.context_tokens)
        return None
    n_sentences = len(spans) if args.n_sentences is None else args.n_sentences
    chosen = select_evenly(first, len(spans), n_sentences)
    selected = [int(i) for i in chosen if ranges[i, 1] > ranges[i, 0]]
    k = args.n_continuations
    n_earlier = len(next(iter(earlier.values()))) if earlier else 0
    if earlier and set(earlier) != set(selected):
        raise ValueError(f"{stored.text_id}: the earlier run measured other sentences")
    rows: list[dict[str, object]] = []
    timer = StageTimer()
    for batch in tqdm(
        batches(selected, [int(ranges[i, 0]) for i in selected], k - n_earlier, args),
        desc=f"{stored.text_id}",
        unit="batch",
        leave=False,
    ):
        drawn = sample_within_memory(
            lm,
            ending,
            token_ids,
            [int(ranges[i, 0]) for i in batch],
            [
                sample_seed(args.seed, stored.text_id, i, n)
                for i in batch
                for n in range(n_earlier, k)
            ],
            k - n_earlier,
            args,
            device,
        )
        timer.lap("lm")
        new = first_sentences([decode(lm, row) for rows_of in drawn for row in rows_of], segmenter)
        step = k - n_earlier
        cut = [
            text
            for n, i in enumerate(batch)
            for text in (*earlier.get(i, []), *new[n * step : (n + 1) * step])
        ]
        timer.lap("sat")
        sentences = [stored.text[spans[i][0] : spans[i][1]] for i in batch]
        embedded = embedder([*sentences, *cut])
        timer.lap("embed")
        for n, i in enumerate(batch):
            samples = embedded[len(batch) + n * k : len(batch) + (n + 1) * k]
            semantic = semantic_measures(embedded[n : n + 1], samples)
            rows.append(
                {
                    "sentence": i,
                    "start": spans[i][0],
                    "end": spans[i][1],
                    "s_sem": semantic.s_sem,
                    "h_sem": semantic.h_sem,
                    "continuations": cut[n * k : (n + 1) * k],
                    # Kept so that fewer continuations can be tried without embedding again.
                    "z_sentence": similarity(embedded[n : n + 1], samples)[0].astype(np.float32),
                    "z_samples": similarity(samples, samples)[np.triu_indices(k, 1)].astype(
                        np.float32
                    ),
                }
            )
    logger.info("%d: %d sentences, seconds by stage %s", stored.text_id, len(rows), timer.totals)
    table = pd.DataFrame(rows).sort_values("sentence", ignore_index=True)
    tau, span_words = word_positions(stored.text, [spans[i] for i in selected], spans[first][0])
    table["tau"] = tau
    table["span_words"] = span_words
    table["paragraph"] = paragraph_of(
        [spans[i][0] for i in selected], [start for start, _ in stored.paragraphs]
    )
    table["text_chars"] = len(stored.text)
    return table


def earlier_continuations(run: Path | None, text_id: int) -> dict[int, list[str]]:
    """Sentence -> its continuations in ``run``, empty where the book was not measured."""
    path = run / f"{text_id}.parquet" if run is not None else None
    if path is None or not path.exists():
        return {}
    table = pd.read_parquet(path, columns=["sentence", "continuations"])
    return {
        int(i): list(texts)
        for i, texts in zip(table["sentence"], table["continuations"], strict=True)
    }


def check_extendable(run: Path, settings: dict[str, object]) -> None:
    """Samples are seeded by their number, so a run that differs only in having fewer of them
    holds the first samples of this one."""
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    earlier, wanted = manifest["settings"], json.loads(json.dumps(settings))
    differing = {k for k in earlier.keys() | wanted.keys() if earlier.get(k) != wanted.get(k)}
    if differing != {"n_continuations"} or (
        earlier["n_continuations"] >= wanted["n_continuations"]
    ):
        raise ValueError(f"{run.name} cannot be extended; it differs in {sorted(differing)}")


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
    parser.add_argument("--n-sentences", type=int, default=None, help="m; every one if left out")
    parser.add_argument("--n-continuations", type=int, required=True, help="K")
    parser.add_argument("--max-new-tokens", type=int, required=True, help="T_max")
    parser.add_argument("--embedder", required=True, help="e, a Sentence Transformers model")
    parser.add_argument("--embedder-revision", default="main")
    parser.add_argument(
        "--batch-size",
        type=int,
        required=True,
        help="sentences sampled together; with --window-tokens, continuations",
    )
    parser.add_argument(
        "--window-tokens",
        type=int,
        default=None,
        help="W: read each window once for all its sentences, with contexts of L to W tokens",
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=None, help="measure only the first n books")
    parser.add_argument(
        "--text-ids", type=int, nargs="+", default=None, help="measure only these books"
    )
    parser.add_argument(
        "--extend",
        type=Path,
        default=None,
        help="a run with fewer continuations and the same settings, whose books keep theirs",
    )
    parser.add_argument(
        "--random-order",
        action="store_true",
        help="order the books by --seed, so that an unfinished run is a random sample",
    )
    parser.add_argument(
        "--reverse",
        action="store_true",
        help="start from the last book, to share a run with a process starting from the first",
    )
    parser.add_argument("--date", default=today())
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.n_continuations < 2:
        parser.error("--n-continuations must be at least 2 for the semantic entropy")
    prose = [output_dir() / "prose" / run for run in args.prose_run]
    preprocessing = one_preprocessing(prose)
    device = torch.device(args.device)
    lm = load_causal_lm(
        args.model, revision=args.revision, device=args.device, dtype=getattr(torch, args.dtype)
    )
    max_positions = int(lm.model.config.max_position_embeddings)
    longest = args.window_tokens or args.context_tokens
    if longest + args.max_new_tokens > max_positions:
        parser.error(
            f"the context plus --max-new-tokens exceeds the model's {max_positions} positions"
        )
    embedder = SentenceEmbedder(
        args.embedder,
        revision=resolve_revision(args.embedder, args.embedder_revision),
        device=args.device,
        batch_size=EMBED_TOGETHER,
    )
    segmenter = SaTSegmenter(device=args.device)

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
        "max_new_tokens": args.max_new_tokens,
        "sampling": "ancestral, temperature 1",
        "shared_context": can_share_context(lm.model),
        "sample_seeds": "one generator per sample, from (seed, text_id, sentence, sample)",
        **embedder.settings,
        "segmentation": segmenter.settings,
        "seed": args.seed,
    }
    if args.window_tokens is not None:
        settings["window_tokens"] = args.window_tokens
    if args.extend is not None:
        check_extendable(args.extend, settings)
    selection = "all" if args.n_sentences is None else f"m{args.n_sentences}"
    run = resolve_run(
        "semantic_measures",
        settings,
        (
            args.model.split("/")[-1],
            f"L{args.context_tokens}-{selection}-K{args.n_continuations}",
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
    ending = ending_tokens(lm)
    pending = [t for t in books if not (destination / f"{t}.parquet").exists()]
    logger.info("%d of %d books to measure into %s", len(pending), len(books), destination)
    if args.random_order:
        np.random.default_rng(args.seed).shuffle(books)
        waiting = set(pending)
        pending = [t for t in books if t in waiting]
    if args.reverse:
        pending.reverse()
    for text_id in tqdm(pending, desc="measuring", unit="book"):
        if (destination / f"{text_id}.parquet").exists():
            continue  # Written since the start by a process from the other end.
        path = next(
            (d / f"{text_id}.json" for d in prose if (d / f"{text_id}.json").exists()), None
        )
        if path is None:
            logger.warning("%d has no preprocessed text in %s", text_id, args.prose_run)
            continue
        earlier = earlier_continuations(args.extend, text_id)
        table = measure_book(
            StoredProse.load(path), lm, ending, segmenter, embedder, args, device, earlier
        )
        if table is not None:
            # Renamed into place, so a book cut off mid-write is measured again on resume.
            partial = destination / f"{text_id}.parquet.partial"
            table.to_parquet(partial, index=False)
            partial.replace(destination / f"{text_id}.parquet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
