"""Shape features, levels and covariate columns of every measured book (docs/research-plan.md).

The token quantities come from scoring runs made with --entropy (and their unit tables from
scripts/aggregate_units.py), the semantic ones from scripts/measure_semantic.py. Writes
outputs/features/<run>/books.parquet (one row per book measured by every source given) and
the semantic features from each half of the continuations to halves.parquet, for the
reliability check.

rye run python scripts/build_features.py --matches <matches.parquet> \
    [--scores outputs/scores/<run> ...] [--semantic outputs/semantic_measures/<run> ...] \
    --volatility-chunk-words <n> --speed-chunk-words <n> --n-parts <n> --n-windows <n> \
    --window-words <n> --smoothing-width <w> --min-trend-length <n> --n-permutations <P> \
    --seed <seed>
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from novel_popularity.analysis import (
    ShapeParams,
    book_features,
    book_rng,
    half_features,
    level_and_spread,
)
from novel_popularity.analysis.shape import too_short
from novel_popularity.config import ensure_dir, output_dir, resolve_run, today
from novel_popularity.measures import token_sentences
from novel_popularity.pipeline import StoredProse, units_dir

logger = logging.getLogger(__name__)

BOOK_COLUMNS = ["text_id", "author", "genre", "ratings_count", "average_rating"]
SEMANTIC_COLUMNS = [
    "sentence",
    "s_sem",
    "h_sem",
    "z_sentence",
    "z_samples",
    "tau",
    "span_words",
    "paragraph",
    "text_chars",
]
"""All but the text of the continuations, which would take most of the memory."""
SHARED_SCORE_SETTINGS = (
    "model_id",
    "model_revision",
    "tokenizer_id",
    "dtype",
    "window_size",
    "context_prefix",
    "preprocessing",
    "entropy",
)
"""Settings every scoring run must agree on; only the prose run (the word range) may differ."""


def settings_of(run: Path) -> dict[str, object]:
    loaded: dict[str, object] = json.loads((run / "manifest.json").read_text(encoding="utf-8"))[
        "settings"
    ]
    return loaded


def token_tables(runs: list[Path]) -> dict[int, pd.DataFrame]:
    """Per-sentence S_tok, H_tok and U of every book in the scoring runs."""
    settings = [settings_of(run) for run in runs]
    shared = {tuple(s.get(key) for key in SHARED_SCORE_SETTINGS) for s in settings}
    if len(shared) != 1:
        raise ValueError("the scoring runs differ in more than their prose run")
    if not settings[0].get("entropy"):
        raise ValueError("the scoring runs stored no entropy; score with --entropy")
    tables: dict[int, pd.DataFrame] = {}
    for run, setting in zip(runs, settings, strict=True):
        prose = output_dir() / "prose" / str(setting["prose_run"])
        context = int(str(setting["context_prefix"]))
        for path in tqdm(sorted(units_dir(run).glob("*.parquet")), desc=run.name, unit="book"):
            text = StoredProse.load(prose / f"{path.stem}.json").text
            table = token_sentences(pd.read_parquet(path), text=text, context_tokens=context)
            if not table.empty:
                tables[int(path.stem)] = table
    return tables


def semantic_tables(runs: list[Path]) -> dict[int, pd.DataFrame]:
    settings = [settings_of(run) for run in runs]
    differing = {json.dumps({k: v for k, v in s.items() if k != "min_words"}) for s in settings}
    if len(differing) > 1:
        logger.warning("the semantic runs differ in more than their word range")
    return {
        int(path.stem): pd.read_parquet(path, columns=SEMANTIC_COLUMNS)
        .sort_values("sentence")
        .reset_index(drop=True)
        for run in runs
        for path in sorted(run.glob("*.parquet"))
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches", type=Path, required=True)
    parser.add_argument("--scores", type=Path, nargs="+", default=[])
    parser.add_argument("--semantic", type=Path, nargs="+", default=[])
    parser.add_argument("--volatility-chunk-words", type=int, required=True)
    parser.add_argument("--speed-chunk-words", type=int, required=True)
    parser.add_argument("--n-parts", type=int, required=True, help="parts for the speed trend")
    parser.add_argument("--n-windows", type=int, required=True, help="windows for reversals")
    parser.add_argument("--window-words", type=int, required=True)
    parser.add_argument("--smoothing-width", type=int, required=True, help="w, odd")
    parser.add_argument("--min-trend-length", type=int, required=True, help="trendet's window_size")
    parser.add_argument("--n-permutations", type=int, required=True, help="P")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--date", default=today())
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not args.scores and not args.semantic:
        parser.error("give --scores, --semantic or both")

    params = ShapeParams(
        volatility_chunk_words=args.volatility_chunk_words,
        speed_chunk_words=args.speed_chunk_words,
        n_parts=args.n_parts,
        n_windows=args.n_windows,
        window_words=args.window_words,
        smoothing_width=args.smoothing_width,
        min_trend_length=args.min_trend_length,
        n_permutations=args.n_permutations,
    )
    books = pd.read_parquet(args.matches, columns=BOOK_COLUMNS).set_index("text_id")
    # Halves only for the semantic quantities: the token ones are exact on every sentence.
    sources: list[tuple[dict[int, pd.DataFrame], bool]] = []
    if args.scores:
        sources.append((token_tables(args.scores), False))
    if args.semantic:
        sources.append((semantic_tables(args.semantic), True))
    common = sorted(set.intersection(*(set(tables) for tables, _ in sources)))
    logger.info("%d books are measured by every source given", len(common))

    rows: list[dict[str, object]] = []
    halves: list[dict[str, object]] = []
    short = {t for t in common if too_short(int(sources[0][0][t]["span_words"].iloc[0]), params)}
    if short:
        logger.warning("%d books are too short for a window or the chunks; left out", len(short))
    common = [t for t in common if t not in short]
    for text_id in tqdm(common, desc="features", unit="book"):
        row: dict[str, object] = {
            "text_id": text_id,
            **{str(k): v for k, v in books.loc[text_id].to_dict().items()},
            "n_chars": int(sources[0][0][text_id]["text_chars"].iloc[0]),
        }
        first: dict[str, object] = {"text_id": text_id, "half": 1}
        second: dict[str, object] = {"text_id": text_id, "half": 2}
        for stream, (tables, split) in enumerate(sources):
            sentences = tables[text_id]
            row |= level_and_spread(sentences)
            row |= book_features(sentences, params, book_rng(args.seed, text_id, 10 * stream))
            if split:
                a, b = half_features(sentences, params, args.seed, text_id, stream=stream + 1)
                first |= a
                second |= b
        rows.append(row)
        if len(first) > 2:
            halves += [first, second]

    run = resolve_run(
        "features",
        {
            "matches": str(args.matches),
            "scores_runs": sorted(run.name for run in args.scores),
            "semantic_runs": sorted(run.name for run in args.semantic),
            **vars(params),
            "seed": args.seed,
        },
        (f"v{args.volatility_chunk_words}-s{args.speed_chunk_words}-c{args.window_words}",),
        date=args.date,
    ).save()
    destination = ensure_dir(run.directory)
    pd.DataFrame(rows).to_parquet(destination / "books.parquet", index=False)
    if halves:
        pd.DataFrame(halves).to_parquet(destination / "halves.parquet", index=False)
    logger.info("wrote features of %d books to %s", len(rows), destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
