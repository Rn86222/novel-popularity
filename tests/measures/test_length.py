"""Removing what sentence length predicts."""

from __future__ import annotations

import numpy as np
import pytest

from novel_popularity.measures import length_residuals


def test_length_residuals_remove_an_exact_log_length_trend() -> None:
    n_tokens = np.array([2, 5, 9, 20, 40])
    values = 1.5 + 0.7 * np.log(n_tokens) + np.array([0.1, -0.1, 0.0, 0.1, -0.1])
    residuals = length_residuals(2.0 + 3.0 * np.log(n_tokens), n_tokens)
    assert np.abs(residuals).max() < 1e-9
    assert length_residuals(values, n_tokens).mean() == pytest.approx(0.0)
