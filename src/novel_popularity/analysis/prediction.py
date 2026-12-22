"""Out-of-sample R^2 of ridge models with and without each measure's features, and its
author-level bootstrap (docs/research-plan.md)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import numpy.typing as npt
import pandas as pd

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True)
class CVParams:
    n_folds: int
    """``G``"""
    n_repeats: int
    """``C``"""
    n_inner_folds: int
    """Folds of the cross-validation inside a training split that chooses the ridge penalty."""
    alphas: tuple[float, ...]
    """Ridge penalties to choose from, on standardised features."""

    def __post_init__(self) -> None:
        if self.n_folds < 2 or self.n_inner_folds < 2:
            raise ValueError("cross-validation needs at least two folds")
        if self.n_repeats < 1:
            raise ValueError("n_repeats must be at least 1")
        if not self.alphas or min(self.alphas) <= 0:
            raise ValueError("alphas must be positive")


def grouped_folds(groups: IntArray, n_folds: int, rng: np.random.Generator) -> IntArray:
    """A fold per row; every group in one fold, groups taken in random order into the
    fold with the fewest rows so far."""
    labels, sizes = np.unique(groups, return_counts=True)
    if len(labels) < n_folds:
        raise ValueError(f"{len(labels)} groups cannot fill {n_folds} folds")
    fold_of_label: dict[int, int] = {}
    filled = np.zeros(n_folds, dtype=np.int64)
    for position in rng.permutation(len(labels)):
        fold = int(np.argmin(filled))
        fold_of_label[int(labels[position])] = fold
        filled[fold] += sizes[position]
    return np.asarray([fold_of_label[int(g)] for g in groups], dtype=np.int64)


def ridge_path(
    x_train: FloatArray, y_train: FloatArray, x_test: FloatArray, alphas: Sequence[float]
) -> FloatArray:
    """``(len(alphas), n_test)`` predictions; features standardised on the training rows and
    the intercept left unpenalised."""
    centre = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    scale[scale == 0] = 1.0
    xs = (x_train - centre) / scale
    xt = (x_test - centre) / scale
    y_mean = y_train.mean()
    u, s, vt = np.linalg.svd(xs, full_matrices=False)
    uty = u.T @ (y_train - y_mean)
    alpha = np.asarray(alphas, dtype=np.float64)[:, None]
    coefficients = (s / (s**2 + alpha) * uty) @ vt
    predictions: FloatArray = coefficients @ xt.T + y_mean
    return predictions


def choose_alpha(
    x: FloatArray, y: FloatArray, groups: IntArray, params: CVParams, rng: np.random.Generator
) -> float:
    """The penalty with the least squared error in grouped cross-validation."""
    folds = grouped_folds(groups, params.n_inner_folds, rng)
    errors = np.zeros(len(params.alphas))
    for fold in range(params.n_inner_folds):
        test = folds == fold
        predictions = ridge_path(x[~test], y[~test], x[test], params.alphas)
        errors += ((predictions - y[test]) ** 2).sum(axis=1)
    return float(params.alphas[int(np.argmin(errors))])


def out_of_fold_r2(
    x: FloatArray,
    y: FloatArray,
    groups: IntArray,
    folds: IntArray,
    params: CVParams,
    rng: np.random.Generator,
) -> tuple[float, dict[int, float]]:
    """R^2 of predictions for each fold from a model fitted on the others, and the penalty
    chosen for each fold."""
    chosen: dict[int, float] = {}
    predictions = np.empty_like(y)
    for fold in np.unique(folds):
        test = folds == fold
        alpha = choose_alpha(x[~test], y[~test], groups[~test], params, rng)
        chosen[int(fold)] = alpha
        predictions[test] = ridge_path(x[~test], y[~test], x[test], [alpha])[0]
    return float(1 - ((y - predictions) ** 2).sum() / ((y - y.mean()) ** 2).sum()), chosen


Subset = frozenset[str]


def needed_subsets(measures: Sequence[str]) -> list[Subset]:
    """None, each alone, all, and all but each."""
    every = frozenset(measures)
    listed = [
        frozenset(),
        *(frozenset([m]) for m in measures),
        every,
        *(every - {m} for m in measures),
    ]
    return list(dict.fromkeys(listed))


def subset_r2(
    covariates: FloatArray,
    features: Mapping[str, FloatArray],
    y: FloatArray,
    groups: IntArray,
    params: CVParams,
    seed: int,
    chosen_alphas: list[dict[str, object]] | None = None,
) -> dict[Subset, float]:
    """Mean R^2 over repeats for each subset; every subset sees the same splits. The penalty
    chosen in each fold is appended to ``chosen_alphas`` when it is given."""
    subsets = needed_subsets(list(features))
    totals = dict.fromkeys(subsets, 0.0)
    repeat_seeds = np.random.SeedSequence(seed).spawn(params.n_repeats)
    for repeat, repeat_seed in enumerate(repeat_seeds):
        folds_seed, inner_seed = repeat_seed.spawn(2)
        folds = grouped_folds(groups, params.n_folds, np.random.default_rng(folds_seed))
        for subset in subsets:
            x = np.column_stack([covariates, *(features[m] for m in sorted(subset))])
            r2, chosen = out_of_fold_r2(
                x, y, groups, folds, params, np.random.default_rng(inner_seed)
            )
            totals[subset] += r2
            if chosen_alphas is not None:
                name = "+".join(sorted(subset)) or "covariates"
                chosen_alphas += [
                    {"features": name, "repeat": repeat, "fold": fold, "alpha": alpha}
                    for fold, alpha in chosen.items()
                ]
    return {subset: total / params.n_repeats for subset, total in totals.items()}


def contributions(r2: Mapping[Subset, float], measures: Sequence[str]) -> dict[str, float]:
    """``single``, ``unique`` and ``shared`` from the R^2 of each subset."""
    every = frozenset(measures)
    empty = r2[frozenset()]
    result = {"r2_covariates": empty, "r2_all": r2[every]}
    for m in measures:
        result[f"single:{m}"] = r2[frozenset([m])] - empty
        result[f"unique:{m}"] = r2[every] - r2[every - {m}]
    result["shared"] = sum(result[f"single:{m}"] for m in measures) - (r2[every] - empty)
    for a, b in combinations(measures, 2):
        result[f"single:{a}-{b}"] = result[f"single:{a}"] - result[f"single:{b}"]
    return result


def estimate(
    covariates: FloatArray,
    features: Mapping[str, FloatArray],
    y: FloatArray,
    groups: IntArray,
    params: CVParams,
    seed: int,
    chosen_alphas: list[dict[str, object]] | None = None,
) -> dict[str, float]:
    r2 = subset_r2(covariates, features, y, groups, params, seed, chosen_alphas)
    return contributions(r2, list(features))


def author_bootstrap(
    covariates: FloatArray,
    features: Mapping[str, FloatArray],
    y: FloatArray,
    groups: IntArray,
    params: CVParams,
    *,
    n_boot: int,
    seed: int,
    draws: range | None = None,
) -> pd.DataFrame:
    """One row of :func:`estimate` per resample of authors with replacement, for the resamples
    numbered ``draws`` (all ``n_boot`` by default). A resampled author's copies keep one
    group, so they land in one fold. Resample ``i`` is the same whichever range it is run in.
    """
    labels = np.unique(groups)
    rows_of = {int(label): np.flatnonzero(groups == label) for label in labels}
    children = np.random.SeedSequence(seed).spawn(n_boot)
    results: list[dict[str, float]] = []
    for i in draws if draws is not None else range(n_boot):
        draw_seed, estimate_seed = children[i].spawn(2)
        drawn = np.random.default_rng(draw_seed).choice(labels, size=len(labels), replace=True)
        rows = np.concatenate([rows_of[int(label)] for label in drawn])
        resampled = {m: f[rows] for m, f in features.items()}
        result = estimate(
            covariates[rows],
            resampled,
            y[rows],
            groups[rows],
            params,
            int(estimate_seed.generate_state(1)[0]),
        )
        results.append({"draw": i, **result})
    return pd.DataFrame(results)


def percentile_interval(draws: pd.DataFrame, level: float = 0.95) -> pd.DataFrame:
    tail = (1 - level) / 2
    values = draws.drop(columns="draw", errors="ignore")
    return values.quantile([tail, 1 - tail]).T.set_axis(["lower", "upper"], axis=1)
