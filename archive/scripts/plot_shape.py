"""Is the relation between surprisal and popularity a straight line?

The prediction comparison in ``prediction.py`` is a ridge fit, so it can only
find monotone relations. Its null result therefore carries two readings that it
cannot tell apart: nothing is there, or something is there that is not a line.

This plots the shape before assuming one, for the features that survived
controls, plus the derived UID measure. Run before adding squared terms to the
model: if the bin means fall on the line, linearity is not what is hiding the
effect and the negative result stands as it is.
"""

from __future__ import annotations

import logging

import pandas as pd

from novel_popularity.analysis import binned_shape, curvature_test
from novel_popularity.config import output_dir
from novel_popularity.plotting import plot_binned_shapes

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

FEATURES: tuple[str, ...] = (
    "std",
    "mean",
    "contour_slope_excess",
    "contour_std_excess",
    "contour_slope_early_excess",
    "uid_nonuniformity_512",
)
"""The mean and spread that survived within authors, the three contour features
that survived controls, and the measure derived from uniform information
density. ``contour_argmin_excess`` is left out: it moves with the bin grid."""


def load() -> pd.DataFrame:
    """Feature table, with the UID columns joined on where they exist."""
    frame = pd.read_parquet(output_dir() / "pilot_features.parquet")
    uid_path = output_dir() / "uid_features.parquet"
    if uid_path.exists():
        uid = pd.read_parquet(uid_path)
        new = [c for c in uid.columns if c.startswith("uid_")]
        frame = frame.merge(uid[["gutenberg_id", *new]], on="gutenberg_id", how="left")
        logger.info("joined %d UID columns for %d books", len(new), uid["gutenberg_id"].nunique())
    return frame


def main() -> None:
    frame = load()
    present = [f for f in FEATURES if f in frame.columns]
    for missing in set(FEATURES) - set(present):
        logger.warning("%s is not in the table", missing)

    shapes = [binned_shape(frame, feature) for feature in present]
    curvatures = {feature: curvature_test(frame, feature) for feature in present}

    summary = pd.DataFrame(
        [{"feature": name, **values} for name, values in curvatures.items()]
    ).sort_values("p_quadratic")
    print(summary.to_string(index=False))

    path = plot_binned_shapes(shapes, curvatures)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
