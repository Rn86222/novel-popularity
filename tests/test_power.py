from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from novel_popularity.power import (
    detectable_gain,
    plant_effect,
    plant_in_block,
    smallest_detectable,
)


def _frame(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    control = rng.standard_normal(n)
    return pd.DataFrame(
        {
            "control": control,
            "outcome": 0.5 * control + rng.standard_normal(n),
            "author_id": np.arange(n) // 2,
        }
    )


def test_planted_predictor_explains_the_share_it_was_asked_for() -> None:
    rng = np.random.default_rng(0)
    residual = rng.standard_normal(200_000)
    total = np.var(residual) / 0.8  # baseline explains a fifth
    outcome = residual + rng.standard_normal(200_000) * np.sqrt(total - np.var(residual))

    planted = plant_effect(residual, gain=0.05, unexplained=0.8, rng=rng)
    share = np.corrcoef(planted, outcome)[0, 1] ** 2 * np.var(outcome) / np.var(outcome)

    assert share == pytest.approx(0.05, abs=0.005)


def test_a_planted_gain_of_zero_leaves_the_predictor_uncorrelated() -> None:
    rng = np.random.default_rng(1)
    residual = rng.standard_normal(50_000)
    planted = plant_effect(residual, gain=0.0, unexplained=0.5, rng=rng)
    assert abs(float(np.corrcoef(planted, residual)[0, 1])) < 0.02


def test_a_gain_beyond_what_the_baseline_leaves_is_refused() -> None:
    rng = np.random.default_rng(2)
    with pytest.raises(ValueError, match="no predictor achieves it"):
        plant_effect(rng.standard_normal(100), gain=0.9, unexplained=0.5, rng=rng)


def test_detection_rises_with_the_size_of_the_planted_effect() -> None:
    curve = detectable_gain(
        _frame(),
        ["control"],
        outcome="outcome",
        gains=(0.0, 0.05),
        n_repeats=8,
        n_bootstrap=200,
    )
    powers = curve.set_index("planted_gain")["power"]
    assert powers[0.0] <= 0.25
    assert powers[0.05] > powers[0.0]


def test_recovered_gain_falls_short_of_the_planted_one() -> None:
    curve = detectable_gain(
        _frame(),
        ["control"],
        outcome="outcome",
        gains=(0.08,),
        n_repeats=5,
        n_bootstrap=100,
    )
    assert 0.0 < float(curve["recovered_gain"].iloc[0]) < 0.08


def test_threshold_is_interpolated_between_the_grid_points_that_bracket_it() -> None:
    curve = pd.DataFrame(
        {"planted_gain": [0.0, 0.01, 0.02], "power": [0.05, 0.6, 1.0], "recovered_gain": [0.0] * 3}
    )
    assert smallest_detectable(curve, target=0.8) == pytest.approx(0.015)


def test_threshold_is_undefined_when_the_sweep_never_reaches_the_target() -> None:
    curve = pd.DataFrame(
        {"planted_gain": [0.0, 0.01], "power": [0.05, 0.2], "recovered_gain": [0.0, 0.0]}
    )
    assert np.isnan(smallest_detectable(curve))


def _block_frame(n: int = 500, width: int = 12, seed: int = 3) -> pd.DataFrame:
    """A baseline, a correlated block, and an outcome the block does not explain."""
    rng = np.random.default_rng(seed)
    control = rng.standard_normal(n)
    shared = rng.standard_normal(n)
    block = {f"b{i}": shared + rng.standard_normal(n) for i in range(width)}
    return pd.DataFrame(
        {
            "control": control,
            **block,
            "outcome": 0.5 * control + rng.standard_normal(n),
            "author_id": np.arange(n) // 2,
        }
    )


def test_an_outcome_planted_in_a_block_is_explained_by_that_block() -> None:
    frame = _block_frame()
    columns = [c for c in frame.columns if c.startswith("b")]
    rng = np.random.default_rng(0)
    target = frame["outcome"].to_numpy(dtype=float)
    baseline = frame[["control"]].to_numpy(dtype=float)
    fitted = baseline @ np.linalg.lstsq(baseline, target, rcond=None)[0]
    residual = target - fitted

    planted = plant_in_block(
        fitted,
        residual,
        frame[columns].to_numpy(dtype=float),
        baseline,
        gain=0.2,
        unexplained=float(np.var(residual) / np.var(target)),
        rng=rng,
    )

    design = np.column_stack([np.ones(len(planted)), baseline, frame[columns].to_numpy(float)])
    fit = design @ np.linalg.lstsq(design, planted, rcond=None)[0]
    small = np.column_stack([np.ones(len(planted)), baseline])
    only_baseline = small @ np.linalg.lstsq(small, planted, rcond=None)[0]
    added = (
        1
        - np.var(planted - fit) / np.var(planted)
        - (1 - np.var(planted - only_baseline) / np.var(planted))
    )
    assert added == pytest.approx(0.2, abs=0.03)


def test_a_block_is_harder_to_detect_in_than_a_single_column() -> None:
    frame = _block_frame()
    columns = [c for c in frame.columns if c.startswith("b")]
    alone = detectable_gain(
        frame, ["control"], outcome="outcome", gains=(0.01,), n_repeats=12, n_bootstrap=200
    )
    in_block = detectable_gain(
        frame,
        ["control"],
        outcome="outcome",
        block_columns=columns,
        gains=(0.01,),
        n_repeats=12,
        n_bootstrap=200,
    )
    assert float(in_block["power"].iloc[0]) <= float(alone["power"].iloc[0])
