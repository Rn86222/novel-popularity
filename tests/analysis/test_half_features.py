"""Reliability halves are made of continuations, not of sentences."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from novel_popularity.analysis import ShapeParams, book_features, book_rng, half_features
from novel_popularity.measures import measures_of_samples

PARAMS = ShapeParams(
    volatility_chunk_words=500,
    speed_chunk_words=250,
    n_parts=5,
    n_windows=100,
    window_words=10000,
    smoothing_width=3,
    min_trend_length=5,
    n_permutations=5,
)


def _book(n: int = 600, k: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "tau": (np.arange(n) + 0.5) / n,
            "paragraph": np.arange(n) // 3,
            "span_words": 20000,
            "z_sentence": list(rng.uniform(0.3, 0.9, size=(n, k)).astype(np.float32)),
            "z_samples": list(rng.uniform(0.3, 0.9, size=(n, k * (k - 1) // 2)).astype(np.float32)),
        }
    )


def test_each_half_uses_every_sentence_and_half_of_the_continuations() -> None:
    book = _book()
    z = [np.stack(book[c].tolist()).astype(np.float64) for c in ("z_sentence", "z_samples")]
    halves = half_features(book, PARAMS, 1, 7, stream=1)
    for features, samples, draw in zip(halves, ([0, 1], [2, 3]), (4, 5), strict=True):
        s_sem, h_sem = measures_of_samples(z[0], z[1], samples)
        whole = book.assign(s_sem=s_sem, h_sem=h_sem)
        assert features == pytest.approx(book_features(whole, PARAMS, book_rng(1, 7, draw)))
