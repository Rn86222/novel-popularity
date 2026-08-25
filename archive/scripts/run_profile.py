"""Test the profile hypothesis as a function of position, not as a slope.

The claim taken from the pictures is that in widely read books the long-range
variation in information is held down early and grows through the second half.
A slope through the profile would test that by assuming it: one number, fitted
under the premise that the effect is a straight line in position.

Instead each book's profile is projected onto a spline basis and the basis
coefficients go in as a block, so the regression estimates a coefficient
function over position. If the hypothesis holds, beta(p) comes out negative
early and positive late — the shape is an output rather than an assumption.
The slope is fitted alongside, as the proxy it replaces.
"""

from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from novel_popularity.analysis import DEFAULT_CONTROLS
from novel_popularity.config import ensure_dir, output_dir
from novel_popularity.features.profile import (
    N_BASIS,
    coarse_share_profile,
    coefficient_function,
    project,
    spline_basis,
)
from novel_popularity.pipeline import surprisal_dir
from novel_popularity.prediction import compare_feature_sets
from novel_popularity.surprisal import ScoredDocument

plt.switch_backend("Agg")
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

BASIS_COLUMNS = [f"profile_basis_{i}" for i in range(N_BASIS)]


def build(features: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Attach basis coefficients and a slope to every book that has a profile."""
    cache = ensure_dir(output_dir()) / "profiles.npz"
    if cache.exists():
        with np.load(cache) as stored:
            ids, profiles = stored["gutenberg_id"], stored["profiles"]
        logger.info("using cached profiles for %d books", len(ids))
    else:
        kept_ids, kept = [], []
        for gutenberg_id in features["gutenberg_id"]:
            path = surprisal_dir() / f"{int(gutenberg_id)}.npz"
            if not path.exists():
                continue
            profile = coarse_share_profile(ScoredDocument.load(path).scored.astype(np.float64))
            if profile.size:
                kept_ids.append(int(gutenberg_id))
                kept.append(profile)
        ids, profiles = np.array(kept_ids), np.vstack(kept)
        np.savez_compressed(cache, gutenberg_id=ids, profiles=profiles)
        logger.info("built profiles for %d books", len(ids))

    basis = spline_basis(profiles.shape[1])
    coefficients = project(profiles, basis)

    positions = np.linspace(0.0, 1.0, profiles.shape[1])
    centred = positions - positions.mean()
    slope = (profiles - profiles.mean(axis=1, keepdims=True)) @ centred / (centred**2).sum()

    table = pd.DataFrame(coefficients, columns=BASIS_COLUMNS)
    table["profile_slope"] = slope
    table["gutenberg_id"] = ids
    return features.merge(table, on="gutenberg_id", how="inner"), basis


def display_beta(frame: pd.DataFrame, basis: np.ndarray, outcome: str) -> np.ndarray:
    """beta(p) from one ridge fit on the whole sample, for the picture only.

    The honest number is the held-out comparison; this curve describes the fit
    and is not a second test of it.
    """
    columns = [*BASIS_COLUMNS, *[c for c in DEFAULT_CONTROLS if c in frame.columns]]
    data = frame[[*columns, outcome]].dropna().astype(float)
    design = data[columns].to_numpy()
    spread = design.std(axis=0)
    spread[spread == 0] = 1.0
    standardised = (design - design.mean(axis=0)) / spread

    target = data[outcome].to_numpy()
    weights = np.linalg.solve(
        standardised.T @ standardised + 10.0 * np.eye(standardised.shape[1]),
        standardised.T @ (target - target.mean()),
    )
    return coefficient_function(weights[:N_BASIS] / spread[:N_BASIS], basis)


def main() -> None:
    features = pd.read_parquet(output_dir() / "pilot_features.parquet")
    frame, basis = build(features)
    logger.info("%d books carry a profile", len(frame))

    sets = {
        "metadata": [c for c in DEFAULT_CONTROLS if c in frame.columns],
        "metadata+slope": [*DEFAULT_CONTROLS, "profile_slope"],
        "metadata+profile": [*DEFAULT_CONTROLS, *BASIS_COLUMNS],
    }

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for panel, outcome in enumerate(("log_ratings_count", "average_rating")):
        print(f"\n=== {outcome} ===")
        print(compare_feature_sets(frame, sets, outcome=outcome).to_string(index=False))

        beta = display_beta(frame, basis, outcome)
        axes[panel].plot(np.linspace(0.0, 1.0, len(beta)), beta, lw=2, color="crimson")
        axes[panel].axhline(0.0, color="grey", lw=0.9)
        axes[panel].set_title(f"beta(p) for {outcome}", fontsize=10)
        axes[panel].set_xlabel("position in book (edges trimmed)")
        axes[panel].set_ylabel(f"effect on {outcome} per unit of profile")
        axes[panel].grid(alpha=0.3)

    figure.tight_layout()
    path = ensure_dir(output_dir() / "figures") / "profile_beta.png"
    figure.savefig(path, dpi=140)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
