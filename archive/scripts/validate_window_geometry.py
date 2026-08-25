"""Determine how much context a scored token needs.

Surprisal falls as context accumulates, so tokens near the head of a window are
scored with too little context and look artificially surprising. Windows tile a
book at a fixed stride, which turns that into a periodic artifact at exactly the
scales the multiscale features measure. The pipeline discards ``context_prefix``
tokens at the head of every window to avoid it, but that value has never been
checked.

Three tests, on the same books:

1. Regress surprisal on position within the window, controlling for position in
   the book. A residual downward trend means the prefix is too short.
2. Rescore with a longer prefix and compare token for token. Once the prefix is
   long enough, adding more must not change the values.
3. Look for excess spectral power at the stride frequency, and check that it
   moves when the stride moves — a peak that tracks the stride is the artifact,
   not the text.

Run:
    rye run python scripts/validate_window_geometry.py --n-books 20
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import signal

from novel_popularity.corpus import load_texts, sample_fiction
from novel_popularity.surprisal import HFSurprisalScorer, iter_windows

DEFAULT_MODEL = "Qwen/Qwen3-1.7B-Base"
WINDOW_SIZE = 4096
PREFIXES = (256, 512, 1024, 2048)
REFERENCE_PREFIX = 3072
"""Prefix used as the stand-in for "enough context". Values from the candidate
prefixes are compared against this; the smallest one that agrees with it wins."""


def within_window_positions(n_tokens: int, window_size: int, context_prefix: int) -> np.ndarray:
    """Position inside its own window for every scored token, book order."""
    positions = np.full(n_tokens, -1, dtype=np.int32)
    for window in iter_windows(n_tokens, window_size, context_prefix):
        local = np.arange(window.score_start - window.start, window.score_end - window.start)
        positions[window.score_start : window.score_end] = local
    return positions


def trend_in_window(surprisal: np.ndarray, positions: np.ndarray) -> dict[str, float]:
    """Slope of surprisal on within-window position, controlling for book position."""
    scored = positions >= 0
    y = surprisal[scored]
    book_position = np.arange(surprisal.shape[0])[scored] / surprisal.shape[0]
    design = sm.add_constant(
        pd.DataFrame({"in_window": positions[scored].astype(float), "in_book": book_position})
    )
    model = sm.OLS(y, design).fit()
    # Scaled to the whole window so the number reads as nats lost across it.
    span = float(positions[scored].max() - positions[scored].min())
    return {
        "slope_per_window": float(model.params["in_window"]) * span,
        "p": float(model.pvalues["in_window"]),
    }


def stride_power_ratio(surprisal: np.ndarray, stride: int) -> float:
    """Power at the stride frequency relative to its neighbourhood.

    A boundary artifact repeats every ``stride`` tokens, so it shows up as a
    narrow peak at 1/stride. Values near 1 mean no peak.
    """
    series = surprisal - np.mean(surprisal)
    frequencies, power = signal.welch(series, nperseg=min(1 << 16, series.shape[0]))
    target = 1.0 / stride
    if target <= frequencies[1] or target >= frequencies[-1]:
        return float("nan")
    at = int(np.argmin(np.abs(frequencies - target)))
    window = slice(max(1, at - 20), min(len(power), at + 21))
    return float(power[at] / np.median(power[window]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--n-books", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    pd.set_option("display.width", 200)

    # Spread across length and era rather than a random draw, so between-book
    # variation in the answer has a chance to show up.
    pool = sample_fiction(400, seed=args.seed).sort_values("n_chars")
    picks = pool.iloc[np.linspace(len(pool) // 4, len(pool) - 1, args.n_books).astype(int)]
    texts = load_texts([int(i) for i in picks["text_id"]])
    print(f"{len(picks)} books, {picks['n_chars'].min():,}-{picks['n_chars'].max():,} chars\n")

    rows = []
    for prefix in (*PREFIXES, REFERENCE_PREFIX):
        scorer = HFSurprisalScorer(args.model, window_size=WINDOW_SIZE, context_prefix=prefix)
        for text_id, text in texts.items():
            document = scorer.score(text, doc_id=str(text_id))
            surprisal = document.surprisal.astype(np.float64)
            positions = within_window_positions(document.n_tokens, WINDOW_SIZE, prefix)
            rows.append(
                {
                    "text_id": text_id,
                    "context_prefix": prefix,
                    "n_tokens": document.n_tokens,
                    **trend_in_window(surprisal, positions),
                    "stride_peak": stride_power_ratio(surprisal[1:], stride=WINDOW_SIZE - prefix),
                    "surprisal": surprisal,
                }
            )
        del scorer
        print(f"scored all books at context_prefix={prefix}")

    results = pd.DataFrame(rows)

    print("\n=== TEST 1: surprisal trend across the window (nats, controlling for book position)")
    print("    a negative slope means tokens are still gaining context when scored")
    summary = results.groupby("context_prefix").agg(
        median_slope=("slope_per_window", "median"),
        worst_slope=("slope_per_window", "min"),
        n_books_with_negative_trend=("slope_per_window", lambda s: int((s < 0).sum())),
        n_significant=("p", lambda s: int((s < 0.05).sum())),
    )
    print(summary.to_string())

    print(f"\n=== TEST 2: agreement with context_prefix={REFERENCE_PREFIX}, per book")
    print("    max |difference| in nats over tokens scored under both settings")
    reference = {
        r["text_id"]: r["surprisal"]
        for _, r in results.iterrows()
        if r["context_prefix"] == REFERENCE_PREFIX
    }
    agreement = []
    for _, row in results[results["context_prefix"] != REFERENCE_PREFIX].iterrows():
        a, b = row["surprisal"], reference[row["text_id"]]
        both = ~np.isnan(a) & ~np.isnan(b)
        difference = np.abs(a[both] - b[both])
        agreement.append(
            {
                "context_prefix": row["context_prefix"],
                "mean_abs_diff": float(difference.mean()),
                "p99_abs_diff": float(np.percentile(difference, 99)),
                "max_abs_diff": float(difference.max()),
            }
        )
    print(
        pd.DataFrame(agreement)
        .groupby("context_prefix")
        .agg(["median", "max"])
        .round(4)
        .to_string()
    )

    print("\n=== TEST 3: spectral power at the stride frequency, relative to neighbours")
    print("    a value near 1 means no periodic boundary artifact")
    print(
        results.groupby("context_prefix")["stride_peak"].agg(["median", "max"]).round(3).to_string()
    )

    print("\n=== between-book spread of the trend (does the answer vary by book?)")
    print(
        results.groupby("context_prefix")["slope_per_window"]
        .describe(percentiles=[0.1, 0.5, 0.9])
        .round(4)
        .to_string()
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
