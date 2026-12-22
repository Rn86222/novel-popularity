"""Sampling continuations from one read of each context."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace

import numpy as np
import torch

from novel_popularity.measures import sample_continuations


class _Layer:
    def __init__(self) -> None:
        self.keys: torch.Tensor | None = None
        self.values: torch.Tensor | None = None


class _Cache:
    """Holds one row per batch row, as the model's cache would."""

    def __init__(self) -> None:
        self.layers = [_Layer()]

    @property
    def rows(self) -> int:
        keys = self.layers[0].keys
        assert keys is not None
        return keys.shape[0]


class _NextIdModel:
    """Predicts ``id + 1`` almost surely, or every id equally when ``uniform``."""

    def __init__(self, vocab: int, *, uniform: bool = False) -> None:
        self.vocab = vocab
        self.uniform = uniform

    def __call__(self, **kwargs: object) -> SimpleNamespace:
        input_ids = kwargs["input_ids"]
        assert isinstance(input_ids, torch.Tensor)
        logits = torch.full((*input_ids.shape, self.vocab), -30.0)
        if self.uniform:
            logits.zero_()
        else:
            logits.scatter_(-1, ((input_ids + 1) % self.vocab).unsqueeze(-1), 30.0)
        cache = kwargs["past_key_values"]
        assert isinstance(cache, _Cache)
        layer = cache.layers[0]
        if layer.keys is None:
            layer.keys = torch.arange(input_ids.shape[0]).unsqueeze(-1).float()
            layer.values = layer.keys.clone()
            keep = kwargs["logits_to_keep"]
            assert isinstance(keep, int)
            return SimpleNamespace(logits=logits[:, -keep:])
        assert cache.rows == input_ids.shape[0]
        return SimpleNamespace(logits=logits)


TOKEN_IDS = np.arange(20, dtype=np.int32)
RANGES = np.array([[0, 4], [4, 7], [7, 15], [15, 20]])


def _run(
    model: _NextIdModel,
    sentences: list[int],
    *,
    seed: int = 0,
    is_done: Callable[[list[int]], bool] = lambda row: False,
) -> list[list[list[int]]]:
    return sample_continuations(
        model,
        TOKEN_IDS,
        [int(RANGES[i, 0]) for i in sentences],
        context_tokens=4,
        n_samples=3,
        max_new_tokens=5,
        new_cache=_Cache,
        generators=[
            torch.Generator().manual_seed(seed + 10 * i + k) for i in sentences for k in range(3)
        ],
        is_done=is_done,
        device=torch.device("cpu"),
    )


def test_samples_continue_from_the_end_of_the_context() -> None:
    results = _run(_NextIdModel(32), [1, 2])
    # The contexts end with ids 3 and 6.
    assert results[0] == [[4, 5, 6, 7, 8]] * 3
    assert results[1] == [[7, 8, 9, 10, 11]] * 3


def test_a_sample_stops_when_it_is_done() -> None:
    results = _run(_NextIdModel(32), [1, 2], is_done=lambda row: len(row) >= 2)
    assert all(len(row) == 2 for r in results for row in r)


def test_samples_depend_on_their_own_seed_and_not_on_the_batch() -> None:
    # Samples finish at different steps, so finished ones leave the batch along the way.
    def done(row: list[int]) -> bool:
        return row[-1] < 15

    together = _run(_NextIdModel(50, uniform=True), [1, 2], seed=7, is_done=done)
    alone = _run(_NextIdModel(50, uniform=True), [2], seed=7, is_done=done)
    assert together[1] == alone[0]
    assert together[0] != together[1]
    lengths = {len(row) for r in together for row in r}
    assert len(lengths) > 1
