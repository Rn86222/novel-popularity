"""Does surprisal predict popularity beyond metadata?

The sweep asks forty separate questions and reports whichever answers survive
correction. This asks one: given what metadata already says about a book, does
knowing its surprisal series say anything more? Feature sets are split along the
classification the repository already fixes in tests — order-invariant statistics
describe the value distribution, order-dependent ``*_excess`` ones describe the
arrangement — so no set is assembled from whichever features happened to win.

    rye run python scripts/run_prediction.py
"""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from novel_popularity.analysis import DEFAULT_CONTROLS
from novel_popularity.config import output_dir
from novel_popularity.features import ORDER_INVARIANT, feature_names
from novel_popularity.prediction import compare_feature_sets

logger = logging.getLogger(__name__)


def build_feature_sets(frame: pd.DataFrame) -> dict[str, list[str]]:
    """Nested sets, each adding one kind of information to the metadata baseline."""
    available = set(frame.columns)
    metadata = [c for c in DEFAULT_CONTROLS if c in available]

    mean_and_spread = sorted(
        name
        for name in feature_names()
        if name in ORDER_INVARIANT and name in available and name not in metadata
    )
    # Only the excess columns: a raw order-dependent value carries the value
    # distribution as well as the arrangement, which would smuggle the distribution into
    # the set that is supposed to isolate temporal structure.
    temporal = sorted(
        name for name in available if name.endswith("_excess") and frame[name].notna().any()
    )
    contour = sorted(name for name in temporal if name.startswith("contour_"))

    return {
        "metadata": metadata,
        "metadata+mean_and_spread": metadata + mean_and_spread,
        "metadata+temporal": metadata + temporal,
        "metadata+contour": metadata + contour,
        "metadata+all": metadata + mean_and_spread + temporal,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", default=str(output_dir() / "pilot_features.parquet"))
    parser.add_argument("--outcome", default="log_ratings_count")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    frame = pd.read_parquet(args.features)
    sets = build_feature_sets(frame)
    for name, columns in sets.items():
        logger.info("%s: %d features", name, len(columns))

    report = compare_feature_sets(
        frame, sets, outcome=args.outcome, n_folds=args.n_folds, seed=args.seed
    )
    print(f"\n=== predicting {args.outcome}, folds split by author ===")
    print(report.to_string(index=False))

    destination = output_dir() / "prediction_report.csv"
    report.to_csv(destination, index=False)
    print(f"\nwritten to {destination}")

    gains = report.set_index("feature_set")
    for name in ("metadata+temporal", "metadata+contour"):
        if name not in gains.index:
            continue
        low, high = float(gains.loc[name, "gain_ci_low"]), float(gains.loc[name, "gain_ci_high"])
        verdict = "adds nothing detectable" if low <= 0 <= high else "adds something"
        print(f"{name}: {verdict} (95% CI {low:+.4f} to {high:+.4f})")


if __name__ == "__main__":
    main()
