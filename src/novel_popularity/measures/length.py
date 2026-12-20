"""Removing the part of a sentence measure that sentence length predicts (docs/research-plan.md)."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

LENGTH_ADJUSTED = ("s_tok", "h_tok", "u")
"""Measures averaged or spread over a sentence's tokens; see docs/research-plan.md."""


def length_residuals(
    values: npt.NDArray[np.float64], n_tokens: npt.NDArray[np.int64]
) -> npt.NDArray[np.float64]:
    """Residuals of one book's ``values`` regressed on ``log n_tokens`` with an intercept."""
    design = np.column_stack([np.ones(len(values)), np.log(n_tokens.astype(np.float64))])
    coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
    residuals: npt.NDArray[np.float64] = values - design @ coefficients
    return residuals
