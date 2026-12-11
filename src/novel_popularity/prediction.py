"""Does the surprisal series predict popularity beyond what metadata already says?

One comparison — metadata alone against metadata plus surprisal — rather than
forty single-feature tests, so there is no family of tests to correct over.

Folds are split by *author*, never by book, and the interval on the difference
resamples authors. A third of this corpus is authors with several works, one with
fifty, so a row-wise split lets a model reach the test set already knowing what
that author scores. Anything added here has to keep both properties.
"""

from __future__ import annotations

import logging

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)

Matrix = npt.NDArray[np.float64]
Vector = npt.NDArray[np.float64]
Index = npt.NDArray[np.int64]

DEFAULT_CONTROLS = (
    "n_tokens",
    "original_publication_year",
)
"""Book length and era: the metadata baseline every comparison is measured
against. Author standing is not here: an author's total ratings include those of
the book being predicted."""

DEFAULT_ALPHAS: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0)
"""Ridge penalties searched inside each training fold. Wide and coarse: the
point is to keep a collinear feature block from blowing up, not to tune."""

DEFAULT_N_FOLDS = 5
DEFAULT_N_BOOTSTRAP = 2_000


def grouped_folds(groups: Index, n_folds: int, seed: int) -> list[Index]:
    """Assign every row to a fold, keeping each group whole.

    Groups are dealt largest first to whichever fold is smallest. Largest first
    matters: this corpus has an author with fifty books, and reaching that group
    after the small ones have been spread around leaves it no empty fold to go
    into, so its fold ends up carrying the giant *and* a share of the rest. The
    shuffle only breaks ties between equal-sized groups.
    """
    if n_folds < 2:
        raise ValueError(f"n_folds must be at least 2, got {n_folds}")
    rng = np.random.default_rng(seed)
    unique = np.unique(groups)
    if unique.shape[0] < n_folds:
        raise ValueError(
            f"{unique.shape[0]} groups cannot fill {n_folds} folds; "
            "a fold with no held-out group yields no out-of-fold prediction"
        )

    shuffled = rng.permutation(unique)
    counts = np.array([int((groups == group).sum()) for group in shuffled])
    order = shuffled[np.argsort(-counts, kind="stable")]

    sizes = np.zeros(n_folds, dtype=np.int64)
    assignment: dict[int, int] = {}
    for group in order:
        fold = int(np.argmin(sizes))
        assignment[int(group)] = fold
        sizes[fold] += int((groups == group).sum())

    fold_of_row = np.array([assignment[int(g)] for g in groups])
    return [np.flatnonzero(fold_of_row == fold).astype(np.int64) for fold in range(n_folds)]


def _ridge_fit(design: Matrix, target: Vector, alpha: float) -> Vector:
    """Closed-form ridge on centred, scaled columns; the intercept is not penalised."""
    n_features = design.shape[1]
    penalty = alpha * np.eye(n_features)
    return np.linalg.solve(design.T @ design + penalty, design.T @ target)


def _standardise(train: Matrix, other: Matrix) -> tuple[Matrix, Matrix]:
    """Scale both blocks by the training block's statistics.

    Using the full sample's mean and scale would let the held-out books inform
    the transform, which is a small leak but a real one.
    """
    centre = train.mean(axis=0)
    spread = train.std(axis=0)
    spread[spread == 0] = 1.0
    return (train - centre) / spread, (other - centre) / spread


def out_of_fold_predictions(
    features: Matrix,
    outcome: Vector,
    groups: Index,
    folds: list[Index],
    *,
    alphas: tuple[float, ...] = DEFAULT_ALPHAS,
    seed: int = 0,
) -> Vector:
    """Predict every book from a model that never saw its author.

    ``groups`` is carried through rather than derived from row positions: the
    penalty is chosen by a further author-grouped split inside the training
    part, and splitting that one by row would put an author on both sides of it.
    """
    predictions = np.full(outcome.shape[0], np.nan)
    all_rows = np.arange(outcome.shape[0], dtype=np.int64)

    for test_rows in folds:
        train_rows = np.setdiff1d(all_rows, test_rows)
        train_x, test_x = _standardise(features[train_rows], features[test_rows])
        train_y = outcome[train_rows]
        train_groups = groups[train_rows]

        n_inner = min(3, np.unique(train_groups).shape[0])
        inner = grouped_folds(train_groups, n_inner, seed)
        best_alpha, best_error = alphas[0], np.inf
        for alpha in alphas:
            errors = []
            for inner_test in inner:
                inner_train = np.setdiff1d(np.arange(train_rows.shape[0]), inner_test)
                a, b = _standardise(train_x[inner_train], train_x[inner_test])
                centre = float(train_y[inner_train].mean())
                weights = _ridge_fit(a, train_y[inner_train] - centre, alpha)
                errors.append(float(np.mean((b @ weights + centre - train_y[inner_test]) ** 2)))
            if float(np.mean(errors)) < best_error:
                best_alpha, best_error = alpha, float(np.mean(errors))

        centre = float(train_y.mean())
        weights = _ridge_fit(train_x, train_y - centre, best_alpha)
        predictions[test_rows] = test_x @ weights + centre

    return predictions


def _r_squared(outcome: Vector, prediction: Vector) -> float:
    residual = float(np.sum((outcome - prediction) ** 2))
    total = float(np.sum((outcome - outcome.mean()) ** 2))
    return 1.0 - residual / total if total > 0 else float("nan")


def fold_units(data: pd.DataFrame, groups: Index, fold_column: str | None) -> Index:
    """What :func:`grouped_folds` keeps whole: the groups, or the fold column's values."""
    if fold_column is None:
        return groups
    units = pd.factorize(data[fold_column])[0].astype(np.int64)
    for group in np.unique(groups):
        if np.unique(units[groups == group]).shape[0] > 1:
            raise ValueError(f"a group spans several values of {fold_column!r}")
    return units


def compare_feature_sets(
    frame: pd.DataFrame,
    feature_sets: dict[str, list[str]],
    *,
    outcome: str = "log_ratings_count",
    group_column: str = "author_id",
    fold_column: str | None = None,
    n_folds: int = DEFAULT_N_FOLDS,
    seed: int = 0,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    baseline: str = "metadata",
    within_group: bool = False,
) -> pd.DataFrame:
    """Out-of-fold performance of each feature set, against ``baseline``.

    Every set is scored on the same folds and the same books, so the difference
    between two rows is a paired comparison rather than two separate estimates.

    With ``within_group``, every column is centred on its group's mean first, so
    the question becomes which of *one author's* books is read more rather than
    which books are — a harder target, since everything an author has in common
    across their books is centred away. Centring leaks nothing across folds
    because a group is never split between them. Groups with one member are
    dropped.

    ``fold_column``, when given, decides the folds while ``group_column`` still
    decides what the interval resamples; each value of it must contain whole groups.
    """
    if fold_column is not None and within_group:
        raise ValueError("fold_column and within_group cannot be combined")
    columns = sorted({c for cols in feature_sets.values() for c in cols})
    extra = [fold_column] if fold_column is not None else []
    missing = [c for c in [*columns, outcome, group_column, *extra] if c not in frame.columns]
    if missing:
        raise KeyError(f"frame is missing {missing}")

    data = frame[[*columns, outcome, group_column, *extra]].dropna()
    logger.info("%d of %d books have every column and a group", len(data), len(frame))

    numeric = [*columns, outcome]
    if within_group:
        counts = data[group_column].value_counts()
        data = data[data[group_column].isin(counts[counts >= 2].index)]
        centred = data[numeric].astype(float) - data.groupby(group_column)[numeric].transform(
            "mean"
        )
        data = pd.concat([centred, data[[group_column]]], axis=1)
        logger.info(
            "within groups: %d books across %d groups with more than one",
            len(data),
            data[group_column].nunique(),
        )

    groups = pd.factorize(data[group_column])[0].astype(np.int64)
    target = data[outcome].to_numpy(dtype=np.float64)
    folds = grouped_folds(fold_units(data, groups, fold_column), n_folds, seed)

    predictions = {
        name: out_of_fold_predictions(
            data[cols].to_numpy(dtype=np.float64), target, groups, folds, seed=seed
        )
        for name, cols in feature_sets.items()
    }
    if baseline not in predictions:
        raise KeyError(f"baseline {baseline!r} is not one of {sorted(predictions)}")

    rng = np.random.default_rng(seed)
    unique_groups = np.unique(groups)
    rows_of_group = [np.flatnonzero(groups == group) for group in unique_groups]
    draws = [
        np.concatenate(
            [rows_of_group[i] for i in rng.integers(len(rows_of_group), size=len(rows_of_group))]
        )
        for _ in range(n_bootstrap)
    ]

    rows = []
    for name, prediction in predictions.items():
        gains = [
            _r_squared(target[d], prediction[d]) - _r_squared(target[d], predictions[baseline][d])
            for d in draws
        ]
        rows.append(
            {
                "feature_set": name,
                "n_features": len(feature_sets[name]),
                "r_squared": _r_squared(target, prediction),
                "spearman": float(stats.spearmanr(target, prediction)[0]),
                "gain_over_baseline": _r_squared(target, prediction)
                - _r_squared(target, predictions[baseline]),
                "gain_ci_low": float(np.quantile(gains, 0.025)),
                "gain_ci_high": float(np.quantile(gains, 0.975)),
                "n_books": len(data),
            }
        )
    return pd.DataFrame(rows).sort_values("r_squared", ascending=False).reset_index(drop=True)
