"""Does the scoring window decide the measured structure?

Surprisal is currently computed over a 4,096-token window, so no token is
conditioned on more than 4,095 preceding ones. A novel is twenty times that. Any
structure observed at coarser scales therefore cannot be the model tracking the
narrative — it is local predictability drifting across the book. The window was
set to suppress a stride artifact, not chosen for what it lets the measurement
see, and the model itself allows 32,768.

What decides whether that matters is not whether the series change. It is
whether books keep their *order*: a correlation with popularity is driven by how
books rank against each other, so a shift that moves every book the same way
changes nothing. This scores the same books under three windows and reports the
rank correlation of each contour feature between them.

Read as agreed in advance:

    rho >= 0.9  the window does not decide the ordering; existing results stand
    rho <= 0.7  the window decides it; the coarse-scale results measure drift
    between     read the 16k point to see whether the change is saturating

Scoring writes to its own directory. It must not touch outputs/surprisal, whose
files would be rescored on sight because their window no longer matches.

Run one setting per GPU, then compare:

    rye run python scripts/validate_context_length.py score --setting 4k  --device cuda:0
    rye run python scripts/validate_context_length.py score --setting 16k --device cuda:1
    rye run python scripts/validate_context_length.py score --setting 32k --device cuda:2
    rye run python scripts/validate_context_length.py compare
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from tqdm import tqdm

from novel_popularity.config import ensure_dir, output_dir
from novel_popularity.corpus import load_texts, to_prose
from novel_popularity.features import contour_features, resample_to_bins
from novel_popularity.pipeline import MIN_CHAR_RETENTION, MIN_TOKENS, build_corpus
from novel_popularity.surprisal import HFSurprisalScorer, ScoredDocument

logger = logging.getLogger(__name__)

MODEL_ID = "Qwen/Qwen3-1.7B-Base"
MODEL_REVISION = "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"

SETTINGS: dict[str, tuple[int, int]] = {
    "4k": (4_096, 2_048),
    "16k": (16_384, 8_192),
    "32k": (32_768, 16_384),
}
"""Window size and context prefix. The half-window ratio is held fixed so that
window length is the only thing that varies; 32k is the model's limit."""

SAMPLE_SEED = 20260819
N_BOOKS = 100
N_STRATA = 4
"""Books are drawn evenly across length strata rather than uniformly. Window
count scales with length, so a uniform draw would leave the comparison resting
on whichever lengths happened to come up."""


def sweep_dir(setting: str) -> Path:
    return output_dir() / "context_sweep" / setting


def sample_books(n_books: int = N_BOOKS, seed: int = SAMPLE_SEED) -> pd.DataFrame:
    """Draw books from the scored corpus, spread evenly over length."""
    corpus = build_corpus()
    strata = pd.qcut(corpus["n_chars"], N_STRATA, labels=False, duplicates="drop")
    per_stratum = n_books // N_STRATA
    drawn = corpus.groupby(strata, group_keys=False).apply(
        lambda group: group.sample(n=min(per_stratum, len(group)), random_state=seed)
    )
    return drawn.sort_values("gutenberg_id").reset_index(drop=True)


def score_setting(setting: str, device: str, *, force: bool = False) -> Path:
    """Score the sample under one window and write its contour features."""
    window_size, context_prefix = SETTINGS[setting]
    books = sample_books()
    destination = ensure_dir(sweep_dir(setting))
    output = destination / "contour_features.parquet"

    scorer = HFSurprisalScorer(
        MODEL_ID,
        revision=MODEL_REVISION,
        device=device,
        window_size=window_size,
        context_prefix=context_prefix,
    )

    pending = [
        int(book["gutenberg_id"])
        for _, book in books.iterrows()
        if force or not (destination / f"{int(book['gutenberg_id'])}.npz").exists()
    ]
    texts = load_texts(pending) if pending else {}
    logger.info("%s: %d of %d books need scoring", setting, len(pending), len(books))

    rows: list[dict[str, object]] = []
    for _, book in tqdm(list(books.iterrows()), desc=f"scoring {setting}", unit="book"):
        gutenberg_id = int(book["gutenberg_id"])
        path = destination / f"{gutenberg_id}.npz"
        document = _load_or_score(path, gutenberg_id, texts, scorer, force=force)
        if document is None:
            continue
        # Contour only: the question is about the coarse scale, and the features
        # that survived controls all live there.
        series = document.scored.astype(np.float64)
        features = contour_features(resample_to_bins(series))
        rows.append(
            {
                "gutenberg_id": gutenberg_id,
                "setting": setting,
                "n_tokens": float(series.shape[0]),
                "mean_surprisal": float(series.mean()),
                **features,
            }
        )

    frame = pd.DataFrame(rows)
    frame.to_parquet(output, index=False)
    logger.info("%s: wrote %d rows to %s", setting, len(frame), output)
    return output


def _load_or_score(
    path: Path,
    gutenberg_id: int,
    texts: dict[int, str],
    scorer: HFSurprisalScorer,
    *,
    force: bool,
) -> ScoredDocument | None:
    if path.exists() and not force:
        cached = ScoredDocument.load(path)
        if cached.metadata.comparability_key() == scorer.metadata.comparability_key():
            return cached
        logger.info("rescoring %d: cached under different settings", gutenberg_id)

    raw = texts.get(gutenberg_id)
    if raw is None:
        logger.warning("%d is not in the corpus snapshot", gutenberg_id)
        return None

    # Same preprocessing as the main pipeline; changing it here would make the
    # comparison about something other than the window.
    text = to_prose(raw)
    if not raw or len(text) / len(raw) < MIN_CHAR_RETENTION:
        logger.warning("%d keeps too little prose; not scoring it", gutenberg_id)
        return None
    if int(scorer.tokenize(text).shape[0]) < MIN_TOKENS:
        logger.info("skipping %d: too short for a novel", gutenberg_id)
        return None

    document = scorer.score(text, doc_id=str(gutenberg_id))
    document.save(path)
    return document


SURVIVING = (
    "contour_slope",
    "contour_std",
    "contour_argmin",
    "contour_slope_early",
)
"""The contour features that survived controls in the second pilot. Reported
first because the decision is about them; the rest follow for context."""


def compare() -> pd.DataFrame:
    """Rank correlation of every contour feature between windows."""
    frames = {}
    for setting in SETTINGS:
        path = sweep_dir(setting) / "contour_features.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{setting} has not been scored yet: {path}")
        frames[setting] = pd.read_parquet(path).set_index("gutenberg_id")

    shared = sorted(set.intersection(*(set(f.index) for f in frames.values())))
    logger.info("comparing %d books scored under all settings", len(shared))

    features = [c for c in frames["4k"].columns if c.startswith("contour_")]
    ordered = [f for f in SURVIVING if f in features] + [f for f in features if f not in SURVIVING]

    rows = []
    for feature in ordered:
        row: dict[str, object] = {"feature": feature, "survived_pilot": feature in SURVIVING}
        for other in ("16k", "32k"):
            a = frames["4k"].loc[shared, feature]
            b = frames[other].loc[shared, feature]
            row[f"rho_4k_{other}"] = float(stats.spearmanr(a, b)[0])
        rows.append(row)
    report = pd.DataFrame(rows)

    print("\n=== mean surprisal by window (must fall as context grows) ===")
    for setting, frame in frames.items():
        print(f"  {setting:>4s}  {frame.loc[shared, 'mean_surprisal'].mean():.4f} nats")

    print("\n=== rank correlation of contour features across windows ===")
    print(report.to_string(index=False))

    decisive = report[report["survived_pilot"]]["rho_4k_32k"]
    print(
        f"\nsurviving features: min rho(4k, 32k) = {decisive.min():.3f}, "
        f"median = {decisive.median():.3f}"
    )
    if decisive.min() >= 0.9:
        print("=> the window does not decide the ordering; existing results stand")
    elif decisive.min() <= 0.7:
        print("=> the window decides the ordering; coarse-scale results measure drift")
    else:
        print("=> ambiguous; read the 16k column for whether the change saturates")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    scorer = subparsers.add_parser("score", help="score the sample under one window")
    scorer.add_argument("--setting", choices=sorted(SETTINGS), required=True)
    scorer.add_argument("--device", default="cuda")
    scorer.add_argument("--force", action="store_true", help="rescore cached books")

    subparsers.add_parser("compare", help="report rank correlations across windows")

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.command == "score":
        score_setting(args.setting, args.device, force=args.force)
    else:
        compare()


if __name__ == "__main__":
    main()
