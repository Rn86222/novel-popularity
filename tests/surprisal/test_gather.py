"""Surprisal and entropy of the predicted distributions inside a window."""

import math

import pytest
import torch

from novel_popularity.surprisal.hf import gather


def test_uniform_prediction_has_surprisal_and_entropy_log_v() -> None:
    surprisal, entropy = gather(torch.zeros(4, 8), torch.tensor([0, 1, 5, 2]), lo=1, hi=4)
    assert surprisal.tolist() == pytest.approx([math.log(8)] * 3)
    assert entropy.tolist() == pytest.approx([math.log(8)] * 3)


def test_a_certain_prediction_has_no_surprisal_or_entropy() -> None:
    logits = torch.full((3, 5), -50.0)
    logits[0, 3] = 50.0
    surprisal, entropy = gather(logits, torch.tensor([0, 3, 0]), lo=1, hi=2)
    assert surprisal.tolist() == pytest.approx([0.0], abs=1e-6)
    assert entropy.tolist() == pytest.approx([0.0], abs=1e-6)
