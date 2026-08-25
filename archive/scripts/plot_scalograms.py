"""Draw the scale-by-position grid for the most- and least-read books.

Every CWT feature in the table collapses this grid to a single number, and all
of them do it in a way that survives shuffling the position axis. Before
designing anything that uses the grid, it is worth seeing what is in one.

The unread end is 26 books tied at zero ratings, so which ten are drawn is a
choice rather than a ranking. They are picked to sit near the read set in
length: the wavelet scales are fixed in tokens, so in a short book the coarse
rows span a large fraction of the whole and are mostly edge effect, and a
comparison between a 30,000-token book and a 200,000-token one would show that
before it showed anything about either book.
"""

from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from novel_popularity.config import ensure_dir, output_dir
from novel_popularity.features.multiscale import TOKENS_PER_POINT, scale_position_energy
from novel_popularity.pipeline import surprisal_dir
from novel_popularity.surprisal import ScoredDocument

plt.switch_backend("Agg")
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

N_BOOKS = 10
N_SCALES = 16

MIN_RATINGS_FOR_AN_AVERAGE = 30
"""Floor for the badly-rated set. An average over three readers is not an
opinion about the book, and without a floor the bottom of the ranking is
whichever novel one person disliked."""


def scale_spans() -> np.ndarray:
    """The width in tokens each row of the grid responds to.

    Mirrors the widths inside ``scale_position_energy``: geometric in points,
    and a point is ``TOKENS_PER_POINT`` tokens.
    """
    return np.geomspace(2, 32, N_SCALES) * TOKENS_PER_POINT


def draw(grid: np.ndarray, row: pd.Series, destination: str, span: tuple[float, float]) -> str:
    """One heatmap: position across, scale up, energy in colour.

    ``span`` fixes the colour range across every image in the run. Left to
    itself imshow scales each picture to its own extremes, which makes the
    images individually readable and mutually meaningless: the same orange
    stands for a different energy in every book, so nothing can be compared
    between two of them.
    """
    figure, axis = plt.subplots(figsize=(9, 4.5))

    # Log energy: the coarse scales carry orders of magnitude more of it, and on
    # a linear scale every book is one bright band with black above it.
    image = axis.imshow(
        np.log10(np.maximum(grid, 1e-12)),
        aspect="auto",
        origin="lower",
        cmap="magma",
        extent=(0.0, 1.0, 0.0, float(N_SCALES)),
        vmin=span[0],
        vmax=span[1],
    )

    spans = scale_spans()
    ticks = range(0, N_SCALES, 3)
    axis.set_yticks([t + 0.5 for t in ticks])
    axis.set_yticklabels([f"{spans[t]:.0f}" for t in ticks])
    axis.set_ylabel("wavelet scale (tokens)")
    axis.set_xlabel("position in book")

    title = str(row["title"])[:60]
    rating = row["average_rating"]
    scored = "unrated" if pd.isna(rating) else f"{rating:.2f} stars"
    axis.set_title(
        f"{title}\n{row['author']}  ·  {scored} from {int(row['ratings_count']):,} ratings"
        f"  ·  {int(row['n_tokens']):,} tokens",
        fontsize=10,
    )
    figure.colorbar(image, ax=axis, label="log10 mean squared coefficient")
    figure.tight_layout()
    figure.savefig(destination, dpi=140)
    plt.close(figure)
    return destination


def select(features: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Three sets: widely read, never rated, and rated badly.

    The second and third are different questions and give different books. A
    novel with no ratings may be one nobody has an opinion about or one nobody
    has entered into Goodreads — the corpus contains a Tolstoy collection at
    zero — whereas a low average is an opinion held by enough readers to mean
    something.
    """
    read = features.nlargest(N_BOOKS, "ratings_count")

    # Every book at zero ties, so which ten are drawn is a choice. They are
    # picked near the read set in length, because the wavelet scales are fixed
    # in tokens: in a short book the coarse rows span much of the whole and are
    # mostly edge effect, and the comparison would show length before anything
    # else.
    unread = features[features["ratings_count"] == 0]
    distance = (unread["n_tokens"] - read["n_tokens"].median()).abs()

    rated = features[features["ratings_count"] >= MIN_RATINGS_FOR_AN_AVERAGE]
    return {
        "popular": read,
        "unrated": unread.loc[distance.nsmallest(N_BOOKS).index],
        "lowrated": rated.nsmallest(N_BOOKS, "average_rating"),
    }


def load_grids(chosen: pd.DataFrame) -> list[tuple[pd.Series, np.ndarray]]:
    """Every book's grid, skipping those with no scored sequence or too few tokens."""
    loaded = []
    for _, row in chosen.iterrows():
        path = surprisal_dir() / f"{int(row['gutenberg_id'])}.npz"
        if not path.exists():
            logger.warning("no scored sequence for %s", row["title"])
            continue
        grid = scale_position_energy(ScoredDocument.load(path).scored.astype(np.float64))
        if not grid.size:
            logger.warning("%s is too short for the grid", row["title"])
            continue
        loaded.append((row, grid))
    return loaded


def main() -> None:
    features = pd.read_parquet(output_dir() / "pilot_features.parquet")
    folder = ensure_dir(output_dir() / "figures" / "scalograms")
    groups = {name: load_grids(chosen) for name, chosen in select(features).items()}

    # One colour range for the whole run, from the pooled percentiles rather
    # than the extremes: a single edge-effect cell would otherwise set the top
    # of the scale and flatten every image below it.
    pooled = np.log10(
        np.maximum(np.concatenate([g.ravel() for b in groups.values() for _, g in b]), 1e-12)
    )
    span = (float(np.percentile(pooled, 1)), float(np.percentile(pooled, 99)))
    logger.info("colour range shared across all images: %.2f to %.2f", *span)

    for name, loaded in groups.items():
        for rank, (row, grid) in enumerate(loaded, start=1):
            safe = "".join(c if c.isalnum() else "_" for c in str(row["title"]))[:40].strip("_")
            draw(grid, row, str(folder / f"{name}_{rank:02d}_{safe}.png"), span)

    compare(
        {name: [g for _, g in loaded] for name, loaded in groups.items()},
        str(folder / "compare_popular_vs_lowrated.png"),
    )
    print(f"\nwrote {len(list(folder.glob('*.png')))} images to {folder}")


def compare(grids: dict[str, list[np.ndarray]], destination: str) -> str:
    """Group means, before and after dividing each book by its own total energy.

    The raw means answer a question already answered: energy is variance, and
    surprisal variance is the one thing known to track how widely a book is
    read, so a brightness difference here restates that and adds nothing.

    Dividing each grid by its own total removes the magnitude and leaves where
    the energy sits — across scales and across the book. A difference that
    survives that is a difference in arrangement, which is what every feature in
    the table was meant to capture and none of them does.
    """
    figure, axes = plt.subplots(2, 3, figsize=(16, 7))
    spans = scale_spans()
    ticks = range(0, N_SCALES, 3)

    for column, (name, stack) in enumerate([(n, grids[n]) for n in ("popular", "lowrated")]):
        raw = np.log10(np.maximum(np.mean(stack, axis=0), 1e-12))
        shares = np.log10(np.mean([g / g.sum() for g in stack], axis=0))
        for panel, (data, label) in enumerate([(raw, "raw"), (shares, "share of book total")]):
            axis = axes[panel][column]
            image = axis.imshow(
                data,
                aspect="auto",
                origin="lower",
                cmap="magma",
                extent=(0.0, 1.0, 0.0, float(N_SCALES)),
            )
            axis.set_title(f"{name} (n={len(stack)}) — {label}", fontsize=10)
            figure.colorbar(image, ax=axis)

    for panel, kind in enumerate(("raw", "share of book total")):
        if kind == "raw":
            left = np.log10(np.maximum(np.mean(grids["popular"], axis=0), 1e-12))
            right = np.log10(np.maximum(np.mean(grids["lowrated"], axis=0), 1e-12))
        else:
            left = np.log10(np.mean([g / g.sum() for g in grids["popular"]], axis=0))
            right = np.log10(np.mean([g / g.sum() for g in grids["lowrated"]], axis=0))
        difference = left - right
        limit = float(np.abs(difference).max())
        axis = axes[panel][2]
        image = axis.imshow(
            difference,
            aspect="auto",
            origin="lower",
            cmap="coolwarm",
            vmin=-limit,
            vmax=limit,
            extent=(0.0, 1.0, 0.0, float(N_SCALES)),
        )
        axis.set_title(f"popular - lowrated ({kind})", fontsize=10)
        figure.colorbar(image, ax=axis)

    for row in axes:
        for axis in row:
            axis.set_yticks([t + 0.5 for t in ticks])
            axis.set_yticklabels([f"{spans[t]:.0f}" for t in ticks])
            axis.set_xlabel("position in book")
            axis.set_ylabel("scale (tokens)")

    figure.tight_layout()
    figure.savefig(destination, dpi=140)
    plt.close(figure)
    logger.info("wrote %s", destination)
    return destination


if __name__ == "__main__":
    main()
