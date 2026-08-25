"""Bound the negative result: what size of effect would this design have seen?

Every prediction comparison run here has returned an interval that straddles
zero. That is only half a result. The other half is the size at which the
comparison starts to see anything, because an effect below it would produce the
same output whether or not it exists.

Two numbers per feature set. The interval on the observed gain says how large
the effect could be and still be consistent with what was measured. The planted
effect sweep says how large it would have to be before the design reported it.
Together they say what has actually been ruled out.

    rye run python scripts/run_power.py

The sweep is the expensive part and splits cleanly: every outcome, baseline and
planting site is independent of the others. Restrict a run to one of each, give
it its own ``--suffix``, and several can share a machine.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from novel_popularity.config import output_dir
from novel_popularity.features import ORDER_INVARIANT, feature_names
from novel_popularity.power import DEFAULT_GAINS, detectable_gain, smallest_detectable
from novel_popularity.prediction import DEFAULT_CONTROLS, compare_feature_sets
from novel_popularity.shrinkage import shrink, variance_components

logger = logging.getLogger(__name__)

OUTCOMES = ("rating_shrunk", "log_ratings_count")
BASELINES = ("metadata", "metadata+mean_and_spread")
PLANTING_SITES: dict[str, str | None] = {
    "single column": None,
    "temporal": "temporal",
    "contour": "contour",
}
"""Where the artificial effect goes. A single added column is the most
favourable case there is — one coefficient, in a direction nothing competes
with. The blocks under test carry ten and forty correlated columns, so the
calibration has to be done inside them as well."""


def feature_blocks(frame: pd.DataFrame, baseline: list[str]) -> dict[str, list[str]]:
    """The three blocks the repository's tests already keep apart."""
    available = set(frame.columns)
    mean_and_spread = sorted(
        name
        for name in feature_names()
        if name in ORDER_INVARIANT and name in available and name not in baseline
    )
    temporal = sorted(
        name for name in available if name.endswith("_excess") and frame[name].notna().any()
    )
    contour = sorted(name for name in temporal if name.startswith("contour_"))
    return {"mean_and_spread": mean_and_spread, "temporal": temporal, "contour": contour}


def comparisons(
    baseline: list[str], blocks: dict[str, list[str]]
) -> dict[str, dict[str, list[str]]]:
    """Two questions, asked as nested comparisons.

    Against metadata alone: does the surprisal series say anything at all.
    Against metadata plus the value distribution: does the *arrangement* of the
    series say anything beyond its mean and spread. Only the second is the
    hypothesis; the first can be carried entirely by how surprising the prose is
    on average, which is not a statement about temporal structure.
    """
    with_level = baseline + blocks["mean_and_spread"]
    return {
        "metadata": {
            "metadata": baseline,
            "metadata+mean_and_spread": with_level,
            "metadata+temporal": baseline + blocks["temporal"],
            "metadata+contour": baseline + blocks["contour"],
        },
        "metadata+mean_and_spread": {
            "metadata+mean_and_spread": with_level,
            "metadata+mean_and_spread+temporal": with_level + blocks["temporal"],
            "metadata+mean_and_spread+contour": with_level + blocks["contour"],
        },
    }


def newest_features() -> Path:
    """The feature table of the most recently dated scoring run.

    Reading the wrong run's table would report the wrong preprocessing without
    saying so, which is why the path is printed rather than assumed.
    """
    candidates = sorted((output_dir() / "scores").glob("*/pilot_features.parquet"))
    if not candidates:
        raise SystemExit(
            f"no feature table under {output_dir() / 'scores'}; run scripts/run_pilot.py first"
        )
    return candidates[-1]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features",
        default=None,
        help="feature table to read; defaults to the newest run under "
        "outputs/scores. The tables are written per run, so reading the wrong one "
        "silently reports the wrong preprocessing",
    )
    parser.add_argument("--n-repeats", type=int, default=30)
    parser.add_argument("--n-bootstrap", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outcomes", nargs="+", default=list(OUTCOMES))
    parser.add_argument(
        "--controls",
        nargs="+",
        default=list(DEFAULT_CONTROLS),
        help="columns forming the metadata baseline. Every gain reported is a gain "
        "over these, so a different set is a different measurement. A dataset with "
        "an exposure clock of its own — time since a work was made available, which "
        "drives a view count and is not what the year of writing measures — adds it "
        "here rather than substituting it for one of the defaults",
    )
    parser.add_argument("--baselines", nargs="+", default=list(BASELINES))
    parser.add_argument("--planted-in", nargs="+", default=list(PLANTING_SITES))
    parser.add_argument(
        "--gains",
        type=float,
        nargs="+",
        default=list(DEFAULT_GAINS),
        help="added R2 values to plant; extend upwards when a block never reaches 80%%",
    )
    parser.add_argument(
        "--skip-observed",
        action="store_true",
        help="skip the observed comparison, which does not depend on the planted sweep",
    )
    parser.add_argument("--suffix", default="", help="appended to the output file names")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    features_path = Path(args.features) if args.features else newest_features()
    print(f"=== features: {features_path}")
    frame = pd.read_parquet(features_path)
    # The shrunk rating needs a per-book average as well as a count. A source
    # carrying only a count — views, downloads — supplies the secondary outcome
    # and not this one, so it is dropped rather than raising on a column that
    # was never going to be there.
    if "ratings_count" not in frame.columns:
        raise SystemExit(
            f"{features_path} has no ratings_count; both outcomes are built from it "
            f"(see novel_popularity.popularity.COUNT_COLUMN)"
        )
    if "average_rating" in frame.columns:
        components = variance_components(
            frame["average_rating"].to_numpy(), frame["ratings_count"].to_numpy()
        )
        frame["rating_shrunk"] = shrink(
            frame["average_rating"].to_numpy(), frame["ratings_count"].to_numpy(), components
        )
    outcomes = [o for o in args.outcomes if o in frame.columns]
    if not outcomes:
        raise SystemExit(
            f"none of {args.outcomes} is available; the table has no outcome to predict"
        )
    if dropped := [o for o in args.outcomes if o not in frame.columns]:
        logger.warning("skipping %s: not in the table", ", ".join(dropped))
    metadata = [c for c in args.controls if c in frame.columns]
    missing = [c for c in args.controls if c not in frame.columns]
    if missing:
        # Every gain reported here is a gain *over this baseline*. A table built
        # against length alone and one built against length, era and author
        # standing are not the same measurement, and nothing in the numbers says
        # which was run, so it is said here and written into the output.
        logger.warning(
            "baseline is missing %s; gains are over %s only",
            ", ".join(missing),
            ", ".join(metadata),
        )
    blocks = feature_blocks(frame, metadata)
    nested = comparisons(metadata, blocks)

    observed, curves, thresholds = [], [], []
    for outcome in outcomes:
        for baseline_name in args.baselines:
            sets = nested[baseline_name]

            if not args.skip_observed:
                report = compare_feature_sets(
                    frame,
                    sets,
                    outcome=outcome,
                    baseline=baseline_name,
                    n_bootstrap=2_000,
                    seed=args.seed,
                )
                report.insert(0, "baseline_columns", " ".join(metadata))
                report.insert(0, "baseline", baseline_name)
                report.insert(0, "outcome", outcome)
                observed.append(report)
                print(f"\n=== predicting {outcome}, over {baseline_name} ===")
                print(report.to_string(index=False))

            for label in args.planted_in:
                block_name = PLANTING_SITES[label]
                curve = detectable_gain(
                    frame,
                    sets[baseline_name],
                    outcome=outcome,
                    block_columns=blocks[block_name] if block_name else None,
                    gains=tuple(args.gains),
                    n_repeats=args.n_repeats,
                    n_bootstrap=args.n_bootstrap,
                    seed=args.seed,
                )
                curve.insert(0, "baseline_columns", " ".join(metadata))
                curve.insert(0, "planted_in", label)
                curve.insert(0, "baseline", baseline_name)
                curve.insert(0, "outcome", outcome)
                curves.append(curve)
                threshold = smallest_detectable(curve)
                thresholds.append(
                    {
                        "outcome": outcome,
                        "baseline": baseline_name,
                        "planted_in": label,
                        "baseline_columns": " ".join(metadata),
                        "smallest_detectable_gain": threshold,
                    }
                )
                print(
                    f"{outcome} over {baseline_name}, planted in {label}: "
                    f"80% power at an added R2 of {threshold:.4f}"
                )

    tables: list[tuple[str, pd.DataFrame]] = [
        ("power_curve", pd.concat(curves)),
        ("power_threshold", pd.DataFrame(thresholds)),
    ]
    if observed:
        tables.append(("power_observed", pd.concat(observed)))
    for name, table in tables:
        # Beside the table they were computed from, not in a shared directory.
        destination = features_path.parent / f"{name}{args.suffix}.csv"
        table.to_csv(destination, index=False)
        print(f"written to {destination}")


if __name__ == "__main__":
    main()
