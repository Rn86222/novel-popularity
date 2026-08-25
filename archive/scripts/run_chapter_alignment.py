"""Does the series notice a chapter starting, or notice the heading we deleted?

Energy rises at chapter starts in the scored corpus. That is the only positive
signal here, and it has an obvious rival: the paragraph filter removes headings,
so the model reads from the end of one chapter into the start of the next with
no marker, and surprisal would rise at such a cut whatever the prose did.

The rival is testable. The same books are rescored with headings kept, which
restores the marker, and the elevation is measured again. If the rise was the
missing marker it should fall; if the prose itself changes at a chapter start it
should survive.

Rescoring is confined to these books and written to its own directory under a
different ``preprocessing`` tag, so the two sets of sequences cannot be pooled
by accident.
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd
from scipy import stats

from novel_popularity.chapters import boundary_columns, elevation_at, prose_and_boundaries
from novel_popularity.config import ensure_dir, output_dir
from novel_popularity.corpus import load_texts
from novel_popularity.features.multiscale import TOKENS_PER_POINT, scale_position_energy
from novel_popularity.pipeline import surprisal_dir
from novel_popularity.surprisal import HFSurprisalScorer, ScoredDocument

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)

MODEL = "Qwen/Qwen3-1.7B-Base"
REVISION = "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"

N_BOOKS = 40
N_PERMUTATIONS = 2_000
N_POSITIONS = 1_000
TOLERANCE_FRACTION = 0.005
MAX_COVERAGE = 0.3
MIN_CHAPTERS = 5

OFFSET_FRACTION = 0.008
"""How far past the boundary the shifted window sits, as a fraction of the book.
Roughly a thousand tokens into a novel of this length: clear of the seam and of
the heading line, inside the opening passage."""


def heading_dir() -> object:
    return ensure_dir(output_dir() / "surprisal_headings")


def rescore(chosen: pd.DataFrame, texts: dict[int, str], *, force: bool) -> None:
    """Score the chosen books from prose that keeps its chapter headings."""
    destination = heading_dir()
    scorer: HFSurprisalScorer | None = None

    for _, row in chosen.iterrows():
        gutenberg_id = int(row["gutenberg_id"])
        path = destination / f"{gutenberg_id}.npz"  # type: ignore[operator]
        if path.exists() and not force:
            continue
        raw = texts.get(gutenberg_id)
        if raw is None:
            continue
        prose, _ = prose_and_boundaries(raw, keep_headings=True)
        if scorer is None:
            scorer = HFSurprisalScorer(
                MODEL, revision=REVISION, preprocessing="paragraphs+headings"
            )
        scorer.score(prose, doc_id=str(gutenberg_id)).save(path)
        logger.info("rescored %s", row["title"])


def measure(
    chosen: pd.DataFrame,
    texts: dict[int, str],
    tokenizer: object,
    *,
    keep_headings: bool,
    offset: int = 0,
) -> pd.DataFrame:
    """Elevation at chapter starts for one scoring of the corpus."""
    folder = heading_dir() if keep_headings else surprisal_dir()
    rng = np.random.default_rng(20260819)
    rows = []

    for _, row in chosen.iterrows():
        gutenberg_id = int(row["gutenberg_id"])
        raw = texts.get(gutenberg_id)
        path = folder / f"{gutenberg_id}.npz"  # type: ignore[operator]
        if raw is None or not path.exists():
            continue

        document = ScoredDocument.load(path)
        grid = scale_position_energy(document.scored.astype(np.float64), n_positions=N_POSITIONS)
        if not grid.size:
            continue

        prose, offsets = prose_and_boundaries(raw, keep_headings=keep_headings)
        encoded = tokenizer(  # type: ignore[operator]
            prose, return_offsets_mapping=True, add_special_tokens=False
        )
        starts = np.array([start for start, _ in encoded["offset_mapping"]], dtype=np.float64)
        columns = boundary_columns(
            offsets,
            starts,
            document.n_tokens,
            n_positions=N_POSITIONS,
            tokens_per_point=TOKENS_PER_POINT,
        )
        if len(columns) < MIN_CHAPTERS:
            continue

        observed, p, coverage = elevation_at(
            grid.sum(axis=0),
            columns,
            tolerance=max(round(TOLERANCE_FRACTION * N_POSITIONS), 1),
            n_permutations=N_PERMUTATIONS,
            rng=rng,
            offset=offset,
        )
        if coverage > MAX_COVERAGE:
            continue
        rows.append(
            {
                "gutenberg_id": gutenberg_id,
                "title": str(row["title"])[:34],
                "n_chapters": len(columns),
                "observed_z": observed,
                "p": p,
            }
        )
    return pd.DataFrame(rows)


def summarise(name: str, results: pd.DataFrame) -> None:
    if results.empty:
        print(f"{name}: no books usable")
        return
    p = float(stats.ttest_1samp(results["observed_z"], 0.0).pvalue)
    print(
        f"{name}: {len(results)} books, {int(results['n_chapters'].sum())} chapter starts, "
        f"mean z = {results['observed_z'].mean():+.4f}, t-test p = {p:.4f}, "
        f"{int((results['p'] < 0.05).sum())}/{len(results)} individually significant"
    )


def main() -> None:
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="rescore even if cached")
    parser.add_argument("--no-rescore", action="store_true", help="only measure what exists")
    parser.add_argument("--shard", type=int, default=0, help="which shard of books to rescore")
    parser.add_argument(
        "--n-shards",
        type=int,
        default=1,
        help="split rescoring across this many processes, one GPU each. Each writes only "
        "its own books, so no two can write the same file at once.",
    )
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    features = pd.read_parquet(output_dir() / "pilot_features.parquet")
    chosen = features.nlargest(N_BOOKS, "ratings_count")
    texts = load_texts([int(i) for i in chosen["gutenberg_id"]])

    if not args.no_rescore:
        shard = chosen.iloc[args.shard :: args.n_shards] if args.n_shards > 1 else chosen
        if args.n_shards > 1:
            logger.info("shard %d/%d: %d books", args.shard, args.n_shards, len(shard))
        rescore(shard, texts, force=args.force)
        if args.n_shards > 1:
            logger.info("shard finished; rerun with --no-rescore once all shards are done")
            return

    shift = round(OFFSET_FRACTION * N_POSITIONS)
    without = measure(chosen, texts, tokenizer, keep_headings=False)
    with_headings = measure(chosen, texts, tokenizer, keep_headings=True)
    shifted_without = measure(chosen, texts, tokenizer, keep_headings=False, offset=shift)
    shifted_kept = measure(chosen, texts, tokenizer, keep_headings=True, offset=shift)

    print()
    summarise("on the boundary, headings removed", without)
    summarise("on the boundary, headings kept   ", with_headings)
    summarise("past the boundary, headings removed", shifted_without)
    summarise("past the boundary, headings kept   ", shifted_kept)

    shared = without.merge(with_headings, on="gutenberg_id", suffixes=("_removed", "_kept"))
    if not shared.empty:
        print(f"\n=== the same {len(shared)} books both ways ===")
        print(
            shared[
                ["title_removed", "n_chapters_removed", "observed_z_removed", "observed_z_kept"]
            ].to_string(index=False)
        )
        difference = shared["observed_z_removed"] - shared["observed_z_kept"]
        paired = float(
            stats.ttest_rel(shared["observed_z_removed"], shared["observed_z_kept"]).pvalue
        )
        print(
            f"\nmean elevation: removed {shared['observed_z_removed'].mean():+.4f}, "
            f"kept {shared['observed_z_kept'].mean():+.4f}, "
            f"difference {difference.mean():+.4f}, paired p = {paired:.4f}"
        )


if __name__ == "__main__":
    main()
