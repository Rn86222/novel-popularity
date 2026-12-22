"""Shape of a measure's series within a book (docs/research-plan.md).

Each feature is read from the series its source used: paragraphs for the swing (Zimmerman
2026), consecutive chunks of words for the volatility (Berger, Kim & Meyer 2021) and the trend
in speed (Laurino Dos Santos & Berger 2022), and overlapping windows of words for the number
and size of reversals (Knight, Rocklage & Bart 2024)."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class ShapeParams:
    volatility_chunk_words: int
    """Size of the consecutive chunks for the volatility (Berger et al.: 500)."""
    speed_chunk_words: int
    """Size of the consecutive chunks for the speed trend (Laurino Dos Santos & Berger: 250)."""
    n_parts: int
    """Parts of the book over which the speed of change is compared (their 5)."""
    n_windows: int
    """Windows for the reversals; they overlap as much as a book's length needs (Knight: 100)."""
    window_words: int
    """Size of every window (Knight et al.: 10,000)."""
    smoothing_width: int
    """Points in the moving average, odd (Knight et al.: 3)."""
    min_trend_length: int
    """trendet's ``window_size``: a trend must run longer than this many points."""
    n_permutations: int
    """``P``"""

    def __post_init__(self) -> None:
        for name in ("volatility_chunk_words", "speed_chunk_words", "window_words"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.n_parts < 2:
            raise ValueError("n_parts must be at least 2")
        if self.n_windows < 3:
            raise ValueError("n_windows must be at least 3")
        if self.smoothing_width < 1 or self.smoothing_width % 2 == 0:
            raise ValueError(
                f"smoothing_width must be odd and positive, got {self.smoothing_width}"
            )
        if self.min_trend_length < 3:
            raise ValueError("trendet requires min_trend_length of at least 3")
        if self.n_permutations < 1:
            raise ValueError("n_permutations must be at least 1")


@dataclass(frozen=True)
class Shape:
    swing: float
    """``V``"""
    reversals: float
    """``R``"""
    reversal_size: float
    """``M``"""
    volatility: float
    """``D``"""
    speed_trend: float
    """``F``"""

    def as_tuple(self) -> tuple[float, float, float, float, float]:
        return (self.swing, self.reversals, self.reversal_size, self.volatility, self.speed_trend)


def standardise(values: FloatArray) -> FloatArray:
    sd = values.std()
    if not np.isfinite(sd) or sd == 0:
        raise ValueError("cannot standardise a series with no spread")
    result: FloatArray = (values - values.mean()) / sd
    return result


def window_bounds(n_windows: int, width: float) -> FloatArray:
    """``(n_windows, 2)`` start and end, as shares of the text, of windows of ``width`` spread
    evenly from the start to the end."""
    if not 0 < width < 1:
        raise ValueError(f"a window must be shorter than the text, got width {width}")
    starts = np.arange(n_windows) * (1 - width) / (n_windows - 1)
    return np.stack([starts, starts + width], axis=1)


def window_means(values: FloatArray, positions: FloatArray, bounds: FloatArray) -> FloatArray:
    """Mean of the values whose position falls in each window; an empty window is interpolated
    linearly, or copies the nearest at an end."""
    order = np.argsort(positions, kind="stable")
    sorted_positions = positions[order]
    totals = np.concatenate([[0.0], np.cumsum(values[order])])
    lo = np.searchsorted(sorted_positions, bounds[:, 0], side="left")
    hi = np.searchsorted(sorted_positions, bounds[:, 1], side="right")
    counts = hi - lo
    filled = counts > 0
    if not filled.any():
        raise ValueError("no window holds a sentence")
    means = np.empty(len(bounds))
    means[filled] = (totals[hi] - totals[lo])[filled] / counts[filled]
    index = np.arange(len(bounds))
    means[~filled] = np.interp(index[~filled], index[filled], means[filled])
    return means


def smooth(series: FloatArray, width: int) -> FloatArray:
    """Centred moving average; at the ends, of the points that exist."""
    kernel = np.ones(width)
    sums = np.convolve(series, kernel, mode="same")
    counts = np.convolve(np.ones(len(series)), kernel, mode="same")
    result: FloatArray = sums / counts
    return result


Trend = tuple[int, int]
"""First and extreme point of a trend."""


def _trendet_trends(element: FloatArray, min_length: int) -> list[Trend]:
    """trendet's ``identify_all_trends`` for one direction: a trend continues while each
    point is below the mean of the trend so far, and counts if longer than ``min_length``;
    it ends at its lowest point. Ported as written, including its tests of ``limit``."""
    limit: float | None = None
    values: list[float] = []
    trends: list[Trend] = []
    start = 0
    for index, value in enumerate(element.tolist()):
        if limit and limit > value:
            values.append(value)
            limit = float(np.mean(values))
        elif limit and limit < value:
            if len(values) > min_length:
                trends.append((start, start + values.index(min(values))))
            limit = None
            values = []
        else:
            start = index
            values.append(value)
            limit = float(np.mean(values))
    return trends


def _keep(trends: list[Trend], others: list[Trend]) -> list[Trend]:
    """trendet's overlap rule: a trend overlapping one of the other direction is kept only if
    it is longer; as written, the last trend of the other direction compared decides."""
    kept = []
    for first, last in trends:
        keep = True
        for other_first, other_last in others:
            if other_first < first < other_last or other_first < last < other_last:
                keep = (last - first) > (other_last - other_first)
            else:
                keep = True
        if keep:
            kept.append((first, last))
    return kept


def reversal_points(series: FloatArray, min_length: int) -> list[int]:
    """Ends of trendet's upward and downward trends, plus the start of a trend that follows
    another of the same direction; detected on the series extended by a flat tail of a fifth
    of its length, so that trends near the end close (Knight et al. 2024, supplement)."""
    n = len(series)
    extended = np.concatenate([series, np.full(n // 5, series[-1])])
    ups = _trendet_trends(-extended, min_length)
    downs = _trendet_trends(extended, min_length)
    kept_ups = _keep(ups, downs)
    kept_downs = _keep(downs, ups)
    labelled = sorted([(f, t, "up") for f, t in kept_ups] + [(f, t, "down") for f, t in kept_downs])
    points = {last for _, last, _ in labelled}
    for (_, _, before), (first, _, after) in pairwise(labelled):
        if before == after:
            points.add(first)
    return sorted(p for p in points if p < n)


def chunk_bounds(n_chunks: int) -> FloatArray:
    """``(n_chunks, 2)`` start and end, as shares of the text, of consecutive equal chunks."""
    edges = np.linspace(0.0, 1.0, n_chunks + 1)
    return np.stack([edges[:-1], edges[1:]], axis=1)


def paragraph_means(values: FloatArray, paragraphs: npt.NDArray[np.int64]) -> FloatArray:
    """Mean of the values in each paragraph that holds any, in text order."""
    _, group = np.unique(paragraphs, return_inverse=True)
    means: FloatArray = np.bincount(group, weights=values) / np.bincount(group)
    return means


def speed_trend(chunks: FloatArray, n_parts: int) -> float:
    """Slope, over the parts of the book in order, of the mean absolute change between
    consecutive chunks within each part."""
    speeds = np.abs(np.diff(chunks))
    part = np.arange(len(speeds)) * n_parts // len(speeds)
    means = np.asarray([speeds[part == k].mean() for k in range(n_parts)])
    slope = np.polyfit(np.arange(1, n_parts + 1, dtype=np.float64), means, 1)[0]
    return float(slope)


def reversals(windows: FloatArray, params: ShapeParams) -> tuple[float, float]:
    """Number of reversal points of the smoothed windows and the mean change between
    successive ones, both ends of the series included."""
    smoothed = smooth(windows, params.smoothing_width)
    points = reversal_points(smoothed, params.min_trend_length)
    path = sorted({0, *points, len(smoothed) - 1})
    return float(len(points)), float(np.mean(np.abs(np.diff(smoothed[path]))))


@dataclass(frozen=True)
class Series:
    """Where a book's sentences fall in each of the series a shape is read from."""

    positions: FloatArray
    paragraphs: npt.NDArray[np.int64]
    volatility_chunks: FloatArray
    speed_chunks: FloatArray
    windows: FloatArray

    @classmethod
    def of(
        cls,
        positions: FloatArray,
        paragraphs: npt.NDArray[np.int64],
        span_words: int,
        params: ShapeParams,
    ) -> Series:
        if too_short(span_words, params):
            raise ValueError(f"a text of {span_words} words is too short for {params}")
        return cls(
            positions=positions,
            paragraphs=paragraphs,
            volatility_chunks=chunk_bounds(span_words // params.volatility_chunk_words),
            speed_chunks=chunk_bounds(span_words // params.speed_chunk_words),
            windows=window_bounds(params.n_windows, params.window_words / span_words),
        )

    def shape(self, standard: FloatArray, params: ShapeParams) -> Shape:
        """All five features of standardised values, before the permutation correction."""
        count, size = reversals(window_means(standard, self.positions, self.windows), params)
        volatility = window_means(standard, self.positions, self.volatility_chunks)
        speed = window_means(standard, self.positions, self.speed_chunks)
        return Shape(
            swing=float(np.mean(paragraph_means(standard, self.paragraphs) ** 2)),
            reversals=count,
            reversal_size=size,
            volatility=float(np.std(np.diff(volatility), ddof=1)),
            speed_trend=speed_trend(speed, params.n_parts),
        )


def shape_features(
    values: FloatArray,
    series: Series,
    params: ShapeParams,
    rng: np.random.Generator,
) -> Shape:
    """Shape of the values less its mean over ``P`` shuffles of them across positions."""
    standard = standardise(values)
    observed = series.shape(standard, params)
    shuffled = np.asarray(
        [
            series.shape(rng.permutation(standard), params).as_tuple()
            for _ in range(params.n_permutations)
        ]
    )
    return Shape(*(np.asarray(observed.as_tuple()) - shuffled.mean(axis=0)).tolist())


def too_short(span_words: int, params: ShapeParams) -> bool:
    """Whether a text of ``span_words`` words is too short for a window, for two volatility
    chunk changes, or for a speed change in every part."""
    return (
        span_words <= params.window_words
        or span_words // params.volatility_chunk_words < 3
        or span_words // params.speed_chunk_words - 1 < params.n_parts
    )


def spearman_brown(half_correlation: float) -> float:
    """Reliability of the whole from the correlation between two halves."""
    return 2 * half_correlation / (1 + half_correlation)
