"""Which order-dependent features measure the text, and which measure the shuffle?

Every ``*_excess`` feature is a measured value minus the value the same numbers
produce in a random order. The subtraction removes what the value distribution
alone would give, but it also injects the shuffle's randomness. For a feature
that carries no order information, what remains *is* that randomness: it still
differs between books, but only by chance, and a block of such features costs
precision without adding anything.

Recomputing every book under a second shuffle seed separates the two. A feature
whose excess ranks books the same way under both seeds is measuring the text. One
whose ranking changes is measuring the shuffle.

    rye run python scripts/run_shuffle_reliability.py --workers 32
"""

from __future__ import annotations

import argparse
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from novel_popularity.config import output_dir
from novel_popularity.features import extract_features

logger = logging.getLogger(__name__)


def excess_under_seeds(path: Path, seeds: tuple[int, ...]) -> dict[str, float] | None:
    """Excess features for one book under each seed, flattened into one row."""
    try:
        with np.load(path) as stored:
            series = np.asarray(stored["surprisal"][1:], dtype=np.float64)
        series = series[np.isfinite(series)]
        row: dict[str, float] = {}
        for seed in seeds:
            features = extract_features(series, shuffle_seed=seed)
            row.update(
                {
                    f"{name}__{seed}": value
                    for name, value in features.items()
                    if name.endswith("_excess")
                }
            )
    except (ValueError, KeyError, OSError) as exc:
        logger.warning("%s: %s", path.name, exc)
        return None
    row["gutenberg_id"] = float(path.stem)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--surprisal", default=str(output_dir() / "surprisal"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0, help="0 for every book")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    paths = sorted(Path(args.surprisal).glob("*.npz"))
    if args.limit:
        paths = paths[: args.limit]
    logger.info("%d books, seeds %s, %d workers", len(paths), args.seeds, args.workers)

    seeds = tuple(args.seeds)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [r for r in pool.map(excess_under_seeds, paths, [seeds] * len(paths)) if r]
    frame = pd.DataFrame(rows)
    logger.info("computed %d books", len(frame))

    first, second = seeds[0], seeds[1]
    names = sorted(c[: -len(f"__{first}")] for c in frame.columns if c.endswith(f"__{first}"))
    report = []
    for name in names:
        a, b = frame[f"{name}__{first}"], frame[f"{name}__{second}"]
        usable = a.notna() & b.notna()
        report.append(
            {
                "feature": name,
                "n": int(usable.sum()),
                "spearman": float(stats.spearmanr(a[usable], b[usable])[0])
                if usable.sum() > 2
                else float("nan"),
                "spread_seed0": float(a[usable].std()),
            }
        )
    table = pd.DataFrame(report).sort_values("spearman")
    destination = output_dir() / "shuffle_reliability.csv"
    table.to_csv(destination, index=False)
    print(table.to_string(index=False))
    print(f"\nwritten to {destination}")


if __name__ == "__main__":
    main()
