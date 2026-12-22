"""How many within-book shuffles P the permutation correction needs (docs/research-plan.md).

For a sample of books, draws many shuffles of each measure's values and compares the Monte
Carlo error of the corrected feature with P shuffles, sd_shuffle / sqrt(P), to the spread of
the corrected feature across books. Writes per-book draws and a summary with the P at which
the error falls to a given share of that spread, to
outputs/measurements/permutation_error/<date>/.

rye run python scripts/measure_permutation_error.py --scores outputs/scores/<run> [...] \
    --n-books <n> --n-draws <n> --target-share <share> --seed <seed> \
    --volatility-chunk-words 500 --speed-chunk-words 250 --n-parts 5 --n-windows 100 \
    --window-words 10000 --smoothing-width 3 --min-trend-length <lambda>
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from tqdm import tqdm

from novel_popularity.analysis import SHAPE_NAMES, ShapeParams, book_rng, measures_in
from novel_popularity.analysis.shape import Series, standardise, too_short
from novel_popularity.config import ensure_dir, output_dir, today
from novel_popularity.measures import LENGTH_ADJUSTED, length_residuals, token_sentences
from novel_popularity.pipeline import StoredProse, units_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, nargs="+", required=True)
    parser.add_argument("--n-books", type=int, required=True)
    parser.add_argument("--n-draws", type=int, required=True, help="shuffles per book")
    parser.add_argument("--target-share", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--volatility-chunk-words", type=int, required=True)
    parser.add_argument("--speed-chunk-words", type=int, required=True)
    parser.add_argument("--n-parts", type=int, required=True)
    parser.add_argument("--n-windows", type=int, required=True)
    parser.add_argument("--window-words", type=int, required=True)
    parser.add_argument("--smoothing-width", type=int, required=True)
    parser.add_argument("--min-trend-length", type=int, required=True)
    parser.add_argument("--date", default=today())
    args = parser.parse_args()

    params = ShapeParams(
        volatility_chunk_words=args.volatility_chunk_words,
        speed_chunk_words=args.speed_chunk_words,
        n_parts=args.n_parts,
        n_windows=args.n_windows,
        window_words=args.window_words,
        smoothing_width=args.smoothing_width,
        min_trend_length=args.min_trend_length,
        n_permutations=args.n_draws,
    )
    tables: list[tuple[Path, Path, dict[str, object]]] = []
    for run in args.scores:
        settings = json.loads((run / "manifest.json").read_text(encoding="utf-8"))["settings"]
        tables += [(run, path, settings) for path in sorted(units_dir(run).glob("*.parquet"))]
    rng = np.random.default_rng(args.seed)
    chosen = [tables[i] for i in rng.permutation(len(tables))]

    rows: list[dict[str, object]] = []
    measured = 0
    for _run, path, settings in tqdm(chosen, desc="books", unit="book"):
        if measured == args.n_books:
            break
        prose = output_dir() / "prose" / str(settings["prose_run"])
        text = StoredProse.load(prose / f"{path.stem}.json").text
        sentences = token_sentences(
            pd.read_parquet(path), text=text, context_tokens=int(str(settings["context_prefix"]))
        )
        if sentences.empty or too_short(int(sentences["span_words"].iloc[0]), params):
            continue
        measured += 1
        series = Series.of(
            sentences["tau"].to_numpy(np.float64),
            sentences["paragraph"].to_numpy(np.int64),
            int(sentences["span_words"].iloc[0]),
            params,
        )
        shuffle_rng = book_rng(args.seed, int(path.stem))
        for measure in measures_in(sentences.columns):
            values = sentences[measure].to_numpy(np.float64)
            if measure in LENGTH_ADJUSTED:
                values = length_residuals(values, sentences["n_tokens"].to_numpy(np.int64))
            standard = standardise(values)
            observed = np.asarray(series.shape(standard, params).as_tuple())
            draws = np.asarray(
                [
                    series.shape(shuffle_rng.permutation(standard), params).as_tuple()
                    for _ in range(args.n_draws)
                ]
            )
            for k, name in enumerate(SHAPE_NAMES):
                rows.append(
                    {
                        "text_id": int(path.stem),
                        "feature": f"{measure}_{name}",
                        "corrected": observed[k] - draws[:, k].mean(),
                        "shuffle_sd": draws[:, k].std(ddof=1),
                    }
                )

    per_book = pd.DataFrame(rows)
    summary = per_book.groupby("feature").agg(
        between_sd=("corrected", "std"), shuffle_sd=("shuffle_sd", "median")
    )
    summary["P_needed"] = np.ceil(
        (summary["shuffle_sd"] / (args.target_share * summary["between_sd"])) ** 2
    ).astype(int)
    destination = ensure_dir(output_dir() / "measurements" / "permutation_error" / args.date)
    per_book.to_csv(destination / "per_book.csv", index=False)
    summary.to_csv(destination / "summary.csv")
    (destination / "settings.json").write_text(
        json.dumps(vars(args), default=str, indent=1), encoding="utf-8"
    )
    print(f"{measured} books")
    print(summary.round(4).to_string())
    print(f"wrote {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
