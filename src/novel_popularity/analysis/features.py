"""Per-book shape features and the level and spread of each measure (docs/research-plan.md)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from novel_popularity.analysis.shape import Series, ShapeParams, shape_features, spearman_brown
from novel_popularity.measures.length import LENGTH_ADJUSTED, length_residuals

MEASURES = ("s_tok", "s_sem", "h_tok", "h_sem", "u")
SHAPE_NAMES = ("V", "R", "M", "D", "F")


def measures_in(columns: object) -> list[str]:
    """The measures among ``columns``, in the plan's order: a run may measure only some."""
    present = set(columns)  # type: ignore[call-overload]  # any iterable of names
    return [m for m in MEASURES if m in present]


def feature_columns(measure: str) -> list[str]:
    return [f"{measure}_{name}" for name in SHAPE_NAMES]


def book_rng(seed: int, text_id: int, stream: int = 0) -> np.random.Generator:
    """One generator per book, so a book's features do not depend on which others are run."""
    return np.random.default_rng(np.random.SeedSequence([seed, text_id, stream]))


def book_features(
    sentences: pd.DataFrame, params: ShapeParams, rng: np.random.Generator
) -> dict[str, float]:
    """Shape features of every measure in ``sentences``, one book's measured sentences in text
    order: ``tau`` (position in words), ``paragraph``, ``span_words`` (the length positions are
    shares of), one column per measure, and ``n_tokens`` for the length-adjusted ones.
    """
    series = Series.of(
        sentences["tau"].to_numpy(np.float64),
        sentences["paragraph"].to_numpy(np.int64),
        int(sentences["span_words"].iloc[0]),
        params,
    )
    result: dict[str, float] = {}
    for measure in measures_in(sentences.columns):
        values = sentences[measure].to_numpy(np.float64)
        if measure in LENGTH_ADJUSTED:
            values = length_residuals(values, sentences["n_tokens"].to_numpy(np.int64))
        shape = shape_features(values, series, params, rng)
        for name, value in zip(
            feature_columns(measure),
            shape.as_tuple(),
            strict=True,
        ):
            result[name] = value
    return result


def level_and_spread(sentences: pd.DataFrame) -> dict[str, float]:
    """Mean and standard deviation of each measure before the length adjustment."""
    result: dict[str, float] = {}
    for measure in measures_in(sentences.columns):
        values = sentences[measure].to_numpy(np.float64)
        result[f"{measure}_mean"] = float(values.mean())
        result[f"{measure}_sd"] = float(values.std())
    return result


def half_features(
    sentences: pd.DataFrame, params: ShapeParams, seed: int, text_id: int, *, stream: int = 0
) -> tuple[dict[str, float], dict[str, float]]:
    """Features from every other measured sentence, starting with the first and the second.

    ``stream`` keeps tables of one book (token and semantic measures) on separate draws.
    """
    return (
        book_features(sentences.iloc[0::2], params, book_rng(seed, text_id, 3 * stream + 1)),
        book_features(sentences.iloc[1::2], params, book_rng(seed, text_id, 3 * stream + 2)),
    )


def reliability(first: pd.DataFrame, second: pd.DataFrame) -> pd.Series:
    """Spearman-Brown reliability of each column, from its correlation across books."""
    columns = [c for c in first.columns if c in second.columns]
    return pd.Series(
        {c: spearman_brown(float(np.corrcoef(first[c], second[c])[0, 1])) for c in columns}
    )


def split_halves(halves: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The two halves of a ``halves.parquet`` table, as features by book in one order."""
    first = halves[halves["half"] == 1].set_index("text_id").sort_index().drop(columns="half")
    second = halves[halves["half"] == 2].set_index("text_id").sort_index().drop(columns="half")
    if not first.index.equals(second.index):
        raise ValueError("the halves do not cover the same books")
    return first, second


def reliability_interval(
    first: pd.DataFrame, second: pd.DataFrame, *, n_boot: int, level: float, seed: int
) -> pd.DataFrame:
    """Reliability of each column with a percentile interval from resampling books."""
    rng = np.random.default_rng(seed)
    draws = pd.DataFrame(
        [
            reliability(first.iloc[rows], second.iloc[rows])
            for rows in (rng.integers(0, len(first), len(first)) for _ in range(n_boot))
        ]
    )
    tail = (1 - level) / 2
    return pd.DataFrame(
        {
            "reliability": reliability(first, second),
            "lower": draws.quantile(tail),
            "upper": draws.quantile(1 - tail),
        }
    )
