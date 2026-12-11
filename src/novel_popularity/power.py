"""How large an effect this design would have caught.

A predictor of known strength is planted in the data, the ordinary comparison is
run on it, and the fraction of runs whose interval clears zero is recorded.
Sweeping the strength gives the size at which the design starts to see, which is
what turns "nothing was found" into "anything above this size would have been".

Planted rather than derived, because the answer has to hold for the design
actually used — ridge penalised inside the training fold, folds split by author,
an interval that resamples authors — all of which an analytic calculation would
assume away.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .prediction import (
    DEFAULT_N_FOLDS,
    Matrix,
    Vector,
    compare_feature_sets,
    fold_units,
    grouped_folds,
    out_of_fold_predictions,
)

logger = logging.getLogger(__name__)

DEFAULT_GAINS: tuple[float, ...] = (0.0, 0.0005, 0.001, 0.002, 0.005, 0.010)
"""Added R2 values to plant, bracketing the effects this corpus has reported."""

DEFAULT_N_REPEATS = 40
"""Draws per planted size. Forty puts about eight points of standard error on a
power near a half, which is enough to place the threshold between grid points
without spending an afternoon on it."""

POWER_TARGET = 0.8


def plant_effect(
    residual: Vector, gain: float, unexplained: float, rng: np.random.Generator
) -> Vector:
    """A predictor whose share of outcome variance beyond the baseline is ``gain``.

    ``residual`` is what the baseline leaves, ``unexplained`` its share of the
    outcome's variance. A predictor correlated ``rho`` with that residual adds
    ``rho**2 * unexplained`` to R2, so the requested gain fixes ``rho``. The rest
    of the predictor is noise, which is what keeps it from being a copy of the
    outcome with a different name.
    """
    if not 0.0 <= gain <= unexplained:
        raise ValueError(f"gain {gain} is outside [0, {unexplained}]: no predictor achieves it")

    rho = float(np.sqrt(gain / unexplained)) if unexplained > 0 else 0.0
    spread = float(residual.std())
    signal = (residual - residual.mean()) / spread if spread > 0 else np.zeros_like(residual)
    noise = rng.standard_normal(residual.shape[0])
    return np.asarray(rho * signal + np.sqrt(1.0 - rho**2) * noise, dtype=np.float64)


def plant_in_block(
    fitted: Vector,
    residual: Vector,
    block: Matrix,
    baseline: Matrix,
    gain: float,
    unexplained: float,
    rng: np.random.Generator,
) -> Vector:
    """An outcome whose extra explainable share lies inside ``block``'s span.

    The alternative — planting one artificial column and handing the comparison
    that column — measures the easiest case there is: a single coefficient, in a
    direction nothing else competes with. The comparison being calibrated hands
    over a whole block of correlated columns and has to find the direction inside
    it, so the calibration has to do the same.

    The direction is drawn isotropically, which makes the answer the typical case
    rather than the best one. An effect aligned with the block's dominant
    direction would be found more easily, one in its weakest direction less.
    """
    if not 0.0 <= gain <= unexplained:
        raise ValueError(f"gain {gain} is outside [0, {unexplained}]: no outcome achieves it")

    spread = block.std(axis=0)
    scaled = (block - block.mean(axis=0)) / np.where(spread > 0, spread, 1.0)
    direction = scaled @ rng.standard_normal(scaled.shape[1])

    # Whatever the baseline already explains is not an addition to it.
    design = np.column_stack([np.ones(direction.shape[0]), baseline])
    coefficients, *_ = np.linalg.lstsq(design, direction, rcond=None)
    direction = direction - design @ coefficients
    if float(direction.std()) == 0.0:
        raise ValueError("the block adds no direction beyond the baseline")
    direction = (direction - direction.mean()) / float(direction.std())

    rho = float(np.sqrt(gain / unexplained)) if unexplained > 0 else 0.0
    drawn: Vector = np.asarray(rng.standard_normal(direction.shape[0]), dtype=np.float64)
    noise = (drawn - drawn.mean()) / float(drawn.std())
    planted = rho * direction + np.sqrt(1.0 - rho**2) * noise
    return np.asarray(fitted + float(residual.std()) * planted, dtype=np.float64)


def detectable_gain(
    frame: pd.DataFrame,
    baseline_columns: list[str],
    *,
    outcome: str,
    block_columns: list[str] | None = None,
    group_column: str = "author_id",
    fold_column: str | None = None,
    gains: tuple[float, ...] = DEFAULT_GAINS,
    n_repeats: int = DEFAULT_N_REPEATS,
    n_folds: int = DEFAULT_N_FOLDS,
    n_bootstrap: int = 500,
    seed: int = 0,
) -> pd.DataFrame:
    """Detection rate against planted effect size, for one outcome and baseline.

    Without ``block_columns`` the effect is planted in a single added column, and
    the answer describes the most favourable case. With them, the effect is
    planted inside the span of those columns and the comparison is handed all of
    them, which is the case the report's tables actually measure.

    Returns one row per size in ``gains``: how often the interval on the gain
    cleared zero, and what gain was recovered. The recovered value sits below the
    planted one because the comparison scores out of fold — the model has to
    estimate the coefficients from the training part, and pays for it.
    """
    columns = [*baseline_columns, *(block_columns or [])]
    extra = [fold_column] if fold_column is not None else []
    data = frame[[*columns, outcome, group_column, *extra]].dropna().reset_index(drop=True)
    groups = pd.factorize(data[group_column])[0].astype(np.int64)
    target = data[outcome].to_numpy(dtype=np.float64)
    baseline = data[baseline_columns].to_numpy(dtype=np.float64)

    folds = grouped_folds(fold_units(data, groups, fold_column), n_folds, seed)
    fitted = out_of_fold_predictions(baseline, target, groups, folds, seed=seed)
    residual = target - fitted
    unexplained = float(np.var(residual) / np.var(target))
    logger.info(
        "%s: %d books, baseline leaves %.3f of the variance, block of %d",
        outcome,
        len(data),
        unexplained,
        len(block_columns or []),
    )
    block = data[block_columns].to_numpy(dtype=np.float64) if block_columns else None

    rows = []
    for gain in gains:
        detected, recovered = 0, []
        for repeat in range(n_repeats):
            rng = np.random.default_rng((seed, repeat, int(gain * 1e6)))
            if block is None:
                planted = data.assign(planted=plant_effect(residual, gain, unexplained, rng))
                sets = {"metadata": baseline_columns, "planted": [*baseline_columns, "planted"]}
                planted_outcome = outcome
            else:
                planted_outcome = f"{outcome}_planted"
                planted = data.assign(
                    **{
                        planted_outcome: plant_in_block(
                            fitted, residual, block, baseline, gain, unexplained, rng
                        )
                    }
                )
                sets = {"metadata": baseline_columns, "planted": columns}
            report = compare_feature_sets(
                planted,
                sets,
                outcome=planted_outcome,
                group_column=group_column,
                fold_column=fold_column,
                n_folds=n_folds,
                n_bootstrap=n_bootstrap,
                seed=repeat,
            ).set_index("feature_set")
            low, estimate = report.loc[["planted"], ["gain_ci_low", "gain_over_baseline"]].to_numpy(
                dtype=np.float64
            )[0]
            detected += bool(low > 0)
            recovered.append(float(estimate))
        rows.append(
            {
                "planted_gain": gain,
                "power": detected / n_repeats,
                "recovered_gain": float(np.median(recovered)),
                "n_repeats": n_repeats,
            }
        )
        logger.info("planted %.4f: power %.2f", gain, rows[-1]["power"])

    return pd.DataFrame(rows)


def smallest_detectable(curve: pd.DataFrame, *, target: float = POWER_TARGET) -> float:
    """The planted size at which power first reaches ``target``, interpolated.

    NaN if the sweep never reaches it, which means the answer is above the grid
    rather than at its top end.
    """
    ordered = curve.sort_values("planted_gain")
    below = ordered[ordered["power"] < target]
    above = ordered[ordered["power"] >= target]
    if above.empty:
        return float("nan")
    if below.empty:
        return float(above["planted_gain"].iloc[0])

    low, high = below.iloc[-1], above.iloc[0]
    if high["power"] == low["power"]:
        return float(high["planted_gain"])
    weight = (target - low["power"]) / (high["power"] - low["power"])
    return float(low["planted_gain"] + weight * (high["planted_gain"] - low["planted_gain"]))
