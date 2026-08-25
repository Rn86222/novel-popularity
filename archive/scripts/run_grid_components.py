"""Let the scale-by-position grid choose its own axes.

Every previous use of this grid reduced it by hand: four scalars that ignore the
order of the positions, then one band summed and profiled. Both choices were
mine, and both came back null. Here the grid goes in whole and a decomposition
finds the axes across books, so what is compared is not a quantity anyone
nominated.

Components are ranked by their relation to the outcome, not by variance. That
distinction has already cost this project once: among the feature principal
components, the fourth carried 5% of the variance and a stronger association
with popularity than the first, so taking the top few by variance would have
discarded it.

Each grid is divided by its own total first. Raw wavelet energy is variance, and
surprisal variance is already known to track readership, so
without that division this would rediscover it in 1,600 dimensions.
"""

from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from novel_popularity.analysis import DEFAULT_CONTROLS
from novel_popularity.config import ensure_dir, output_dir
from novel_popularity.features.multiscale import TOKENS_PER_POINT, scale_position_energy
from novel_popularity.pipeline import surprisal_dir
from novel_popularity.prediction import compare_feature_sets
from novel_popularity.surprisal import ScoredDocument

plt.switch_backend("Agg")
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

N_COMPONENTS = 20
N_SHOWN = 4
OUTCOME = "log_ratings_count"


def grids(features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Every book's grid as a share of its own total, flattened."""
    cache = ensure_dir(output_dir()) / "grids.npz"
    if cache.exists():
        with np.load(cache) as stored:
            return stored["gutenberg_id"], stored["flat"], tuple(stored["shape"])  # type: ignore[return-value]

    ids, flat, shape = [], [], (0, 0)
    for gutenberg_id in features["gutenberg_id"]:
        path = surprisal_dir() / f"{int(gutenberg_id)}.npz"
        if not path.exists():
            continue
        grid = scale_position_energy(ScoredDocument.load(path).scored.astype(np.float64))
        if not grid.size:
            continue
        shape = grid.shape
        ids.append(int(gutenberg_id))
        flat.append((grid / grid.sum()).ravel())

    stacked = np.vstack(flat)
    np.savez_compressed(cache, gutenberg_id=np.array(ids), flat=stacked, shape=np.array(shape))
    logger.info("built %d grids of shape %s", len(ids), shape)
    return np.array(ids), stacked, shape


def main() -> None:
    features = pd.read_parquet(output_dir() / "pilot_features.parquet")
    ids, flat, shape = grids(features)
    logger.info("%d books, %d cells each", *flat.shape)

    # Log first: the cell values span orders of magnitude across scales, so a
    # decomposition on the raw shares would describe the coarse rows only.
    values = np.log10(np.maximum(flat, 1e-12))
    centred = values - values.mean(axis=0)
    _, singular, right = np.linalg.svd(centred, full_matrices=False)
    scores = centred @ right[:N_COMPONENTS].T
    explained = (singular**2 / (singular**2).sum())[:N_COMPONENTS]

    columns = [f"grid_pc{i}" for i in range(N_COMPONENTS)]
    table = pd.DataFrame(scores, columns=columns)
    table["gutenberg_id"] = ids
    frame = features.merge(table, on="gutenberg_id", how="inner")

    rows = []
    for i, column in enumerate(columns):
        pair = frame[[column, OUTCOME]].dropna()
        rho, p = stats.spearmanr(pair[column], pair[OUTCOME])
        rows.append(
            {"component": column, "variance_share": explained[i], "spearman_rho": rho, "p": p}
        )
    ranked = pd.DataFrame(rows).sort_values("p")
    print(ranked.to_string(index=False))

    sets = {
        "metadata": [c for c in DEFAULT_CONTROLS if c in frame.columns],
        "metadata+grid (20 pc)": [*DEFAULT_CONTROLS, *columns],
        "metadata+grid (top 5 by variance)": [*DEFAULT_CONTROLS, *columns[:5]],
        "metadata+grid (top 5 by outcome)": [
            *DEFAULT_CONTROLS,
            *ranked["component"].head(5).tolist(),
        ],
    }
    for within in (False, True):
        print(f"\n=== {OUTCOME}, {'within author' if within else 'between books'} ===")
        print(
            compare_feature_sets(frame, sets, outcome=OUTCOME, within_group=within).to_string(
                index=False
            )
        )

    spans = np.geomspace(2, 32, shape[0]) * TOKENS_PER_POINT
    figure, axes = plt.subplots(1, N_SHOWN, figsize=(5 * N_SHOWN, 4))
    for panel, component in enumerate(ranked["component"].head(N_SHOWN)):
        index = columns.index(component)
        loading = right[index].reshape(shape)
        limit = float(np.abs(loading).max())
        image = axes[panel].imshow(
            loading,
            aspect="auto",
            origin="lower",
            cmap="coolwarm",
            vmin=-limit,
            vmax=limit,
            extent=(0.0, 1.0, 0.0, shape[0]),
        )
        detail = ranked[ranked["component"] == component].iloc[0]
        axes[panel].set_title(
            f"{component}: rho={detail['spearman_rho']:+.3f}, "
            f"{100 * detail['variance_share']:.1f}% of variance",
            fontsize=9,
        )
        axes[panel].set_yticks([t + 0.5 for t in range(0, shape[0], 3)])
        axes[panel].set_yticklabels([f"{spans[t]:.0f}" for t in range(0, shape[0], 3)])
        axes[panel].set_xlabel("position in book")
        axes[panel].set_ylabel("scale (tokens)")
        figure.colorbar(image, ax=axes[panel])

    figure.tight_layout()
    path = ensure_dir(output_dir() / "figures") / "grid_components.png"
    figure.savefig(path, dpi=140)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
