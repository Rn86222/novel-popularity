"""Single, unique and shared contributions of each measure to predicting one popularity
outcome, with author-bootstrap intervals and feature reliabilities (docs/research-plan.md).

Writes estimate.json, chosen_alphas.csv, bootstrap.parquet, intervals.csv, reliability.csv
and feature_correlations.csv to outputs/estimates/<run>.

rye run python scripts/estimate_contributions.py --features outputs/features/<run> \
    --outcome ratings_count|average_rating [--min-ratings <n_min>] --folds <G> --repeats <C> \
    --inner-folds <n> --alphas <a> <a> ... --n-boot <N_boot> --seed <seed> [--jobs <n>]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

# The ridge fits are small: multithreaded BLAS on a busy machine made one estimate over a
# hundred times slower than a single thread (3.0 s against 0.026 s on 60 books).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import numpy.typing as npt
import pandas as pd
from tqdm import tqdm

from novel_popularity.analysis import (
    MEASURES,
    CVParams,
    author_bootstrap,
    covariate_table,
    estimate,
    feature_columns,
    percentile_interval,
    reliability,
    split_halves,
)
from novel_popularity.config import ensure_dir, resolve_run, today

logger = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float64]

BOOT_CHUNK = 25
"""Resamples per saved file."""


def outcome(
    books: pd.DataFrame, name: str, min_ratings: int | None
) -> tuple[pd.DataFrame, FloatArray]:
    """The books the outcome is defined for, and log(1 + ratings) or the mean rating."""
    if name == "ratings_count":
        return books, np.log1p(books["ratings_count"].to_numpy(np.float64))
    if min_ratings is None:
        raise ValueError("the mean rating needs --min-ratings")
    kept = books[books["ratings_count"] >= min_ratings]
    return kept, kept["average_rating"].to_numpy(np.float64)


def save_draws(resample: partial[pd.DataFrame], draws: range, path: Path) -> None:
    """Written under another name first, so an interrupted file is not taken as finished."""
    partial_path = path.with_suffix(".tmp")
    resample(draws=draws).to_parquet(partial_path, index=False)
    partial_path.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--outcome", choices=["ratings_count", "average_rating"], required=True)
    parser.add_argument("--min-ratings", type=int, default=None, help="n_min, for average_rating")
    parser.add_argument("--folds", type=int, required=True, help="G")
    parser.add_argument("--repeats", type=int, required=True, help="C")
    parser.add_argument("--inner-folds", type=int, required=True)
    parser.add_argument("--alphas", type=float, nargs="+", required=True)
    parser.add_argument("--n-boot", type=int, required=True, help="N_boot, at least 1000")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--jobs", type=int, default=1, help="bootstrap processes")
    parser.add_argument("--date", default=today())
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.n_boot < 1000:
        parser.error("docs/research-plan.md asks for at least 1000 bootstrap resamples")

    params = CVParams(
        n_folds=args.folds,
        n_repeats=args.repeats,
        n_inner_folds=args.inner_folds,
        alphas=tuple(args.alphas),
    )
    books, target = outcome(
        pd.read_parquet(args.features / "books.parquet"), args.outcome, args.min_ratings
    )
    covariates = covariate_table(books).to_numpy(np.float64)
    measured = [m for m in MEASURES if all(c in books.columns for c in feature_columns(m))]
    features = {m: books[feature_columns(m)].to_numpy(np.float64) for m in measured}
    groups = pd.factorize(books["author"])[0].astype(np.int64)

    run = resolve_run(
        "estimates",
        {
            "features_run": args.features.name,
            "outcome": args.outcome,
            "min_ratings": args.min_ratings,
            **{k: list(v) if isinstance(v, tuple) else v for k, v in vars(params).items()},
            "n_boot": args.n_boot,
            "seed": args.seed,
        },
        (args.features.name.split("_", 1)[1], args.outcome),
        date=args.date,
    ).save()
    destination = ensure_dir(run.directory)
    logger.info("%d books by %d authors", len(books), len(np.unique(groups)))

    estimate_seed, bootstrap_seed = (
        int(child.generate_state(1)[0]) for child in np.random.SeedSequence(args.seed).spawn(2)
    )
    chosen_alphas: list[dict[str, object]] = []
    point = estimate(covariates, features, target, groups, params, estimate_seed, chosen_alphas)
    pd.DataFrame(chosen_alphas).to_csv(destination / "chosen_alphas.csv", index=False)
    (destination / "estimate.json").write_text(json.dumps(point, indent=1), encoding="utf-8")

    # Saved in chunks, so an interrupted run keeps the resamples it finished.
    chunks = ensure_dir(destination / "bootstrap")
    resample = partial(
        author_bootstrap,
        covariates,
        features,
        target,
        groups,
        params,
        n_boot=args.n_boot,
        seed=bootstrap_seed,
    )
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = [
            pool.submit(
                save_draws, resample, range(start, min(start + BOOT_CHUNK, args.n_boot)), path
            )
            for start in range(0, args.n_boot, BOOT_CHUNK)
            if not (path := chunks / f"{start:06d}.parquet").exists()
        ]
        for future in tqdm(
            as_completed(futures), total=len(futures), desc="bootstrap", unit="chunk"
        ):
            future.result()
    draws = pd.concat([pd.read_parquet(p) for p in sorted(chunks.glob("*.parquet"))])
    draws.to_parquet(destination / "bootstrap.parquet", index=False)
    intervals = percentile_interval(draws)
    intervals.insert(0, "estimate", pd.Series(point))
    intervals.to_csv(destination / "intervals.csv")

    halves_path = args.features / "halves.parquet"
    if halves_path.exists():
        halves = pd.read_parquet(halves_path)
        first, second = split_halves(halves[halves["text_id"].isin(books["text_id"])])
        reliability(first, second).to_csv(destination / "reliability.csv", header=["reliability"])
    columns = [c for m in measured for c in feature_columns(m)]
    books[columns].corr().to_csv(destination / "feature_correlations.csv")
    logger.info("wrote %s", destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
