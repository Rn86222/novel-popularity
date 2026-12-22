"""Split-half reliability of every shape feature in several feature runs, side by side, to
choose the feature settings (docs/research-plan.md, 結果を読むための確認).

Writes outputs/measurements/feature_reliability/<date>/reliability.csv with each run's
settings and prints the table.

rye run python scripts/compare_reliability.py outputs/features/<run> [...] --n-boot <n> \
    --level <share> --seed <seed>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from novel_popularity.analysis import reliability_interval, split_halves
from novel_popularity.config import ensure_dir, output_dir, today


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path, nargs="+")
    parser.add_argument("--n-boot", type=int, required=True, help="resamples of books")
    parser.add_argument("--level", type=float, required=True, help="interval level, e.g. 0.8")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--date", default=today())
    args = parser.parse_args()

    tables = []
    for run in args.features:
        settings = json.loads((run / "manifest.json").read_text(encoding="utf-8"))["settings"]
        first, second = split_halves(pd.read_parquet(run / "halves.parquet"))
        table = reliability_interval(
            first, second, n_boot=args.n_boot, level=args.level, seed=args.seed
        )
        table.index.name = "feature"
        table = table.reset_index()
        table.insert(0, "run", run.name)
        table.insert(1, "books", len(first))
        for key in ("chunk_chars", "window_chars", "n_windows", "smoothing_width"):
            table[key] = settings[key]
        tables.append(table)
    result = pd.concat(tables, ignore_index=True)
    destination = ensure_dir(output_dir() / "measurements" / "feature_reliability" / args.date)
    result.to_csv(destination / "reliability.csv", index=False)
    (destination / "settings.json").write_text(
        json.dumps(vars(args), default=str, indent=1), encoding="utf-8"
    )
    cell = (
        result["reliability"].round(2).astype(str)
        + " ["
        + result["lower"].round(2).astype(str)
        + ", "
        + result["upper"].round(2).astype(str)
        + "]"
    )
    shown = result.assign(
        cell=cell,
        setting=result["chunk_chars"].astype(str) + "/" + result["window_chars"].astype(str),
    )
    print(
        shown.pivot_table(
            index="feature", columns="setting", values="cell", aggfunc="first"
        ).to_string()
    )
    print(result.groupby("run")["books"].first().to_string())
    print(f"wrote {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
