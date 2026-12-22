from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from novel_popularity.corpus.prose import Span
from novel_popularity.measures import (
    SentenceResult,
    first_sentences,
    first_with_full_context,
    length_residuals,
    measure_and_sample,
    paragraph_finished,
    positions,
    select_evenly,
    semantic_measures,
    sentence_token_ranges,
    summarise,
    token_surprisal_and_entropy,
)


def test_selection_spreads_evenly_and_keeps_everything_when_short() -> None:
    assert select_evenly(0, 10, 5).tolist() == [0, 2, 4, 6, 8]
    assert select_evenly(3, 13, 2).tolist() == [5, 10]
    assert select_evenly(2, 5, 10).tolist() == [2, 3, 4]


def test_sentences_starting_inside_the_first_context_are_skipped() -> None:
    ranges = np.array([[0, 3], [3, 6], [6, 9], [9, 12]])
    assert first_with_full_context(ranges, 5) == 2
    assert first_with_full_context(ranges, 6) == 2
    assert first_with_full_context(ranges, 20) == 4


def test_a_sentence_owns_the_tokens_that_end_in_it() -> None:
    # "Ab. Cd." tokenised as "Ab", ".", " Cd", "."
    offsets = np.array([[0, 2], [2, 3], [3, 6], [6, 7]])
    assert sentence_token_ranges(offsets, [(0, 3), (4, 7)]).tolist() == [[0, 2], [2, 4]]


def test_position_runs_from_the_first_measured_sentence_to_the_end() -> None:
    spans = [(0, 10), (10, 20), (20, 30)]
    assert positions(spans, np.array([1, 2]), 1, 30).tolist() == [0.25, 0.75]


def test_token_summaries() -> None:
    result = summarise(np.array([1.0, 2.0, 3.0]), np.array([4.0, 4.0, 4.0]))
    assert (result.s_tok, result.h_tok, result.n_tokens) == (2.0, 4.0, 3)
    assert result.u == pytest.approx(2 / 3)


def test_uniform_prediction_has_surprisal_and_entropy_log_v() -> None:
    surprisal, entropy = token_surprisal_and_entropy(torch.zeros(2, 8), torch.tensor([1, 5]))
    assert surprisal == pytest.approx([math.log(8)] * 2)
    assert entropy == pytest.approx([math.log(8)] * 2)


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
) -> list[SentenceResult]:
    return measure_and_sample(
        model,
        TOKEN_IDS,
        RANGES,
        sentences,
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


def test_token_measures_line_up_context_and_targets_across_a_padded_batch() -> None:
    results = _run(_NextIdModel(32), [1, 2, 3])
    assert [r.token.n_tokens for r in results] == [3, 8, 5]
    assert all(r.token.s_tok < 1e-6 for r in results)


def test_samples_continue_from_the_end_of_the_context() -> None:
    results = _run(_NextIdModel(32), [1, 2])
    # The contexts end with ids 3 and 6.
    assert results[0].continuations == [[4, 5, 6, 7, 8]] * 3
    assert results[1].continuations == [[7, 8, 9, 10, 11]] * 3


def test_a_sample_stops_when_it_is_done() -> None:
    results = _run(_NextIdModel(32), [1, 2], is_done=lambda row: len(row) >= 2)
    assert all(len(row) == 2 for r in results for row in r.continuations)


def test_samples_depend_on_their_own_seed_and_not_on_the_batch() -> None:
    # Samples finish at different steps, so finished ones leave the batch along the way.
    def done(row: list[int]) -> bool:
        return row[-1] < 15

    together = _run(_NextIdModel(50, uniform=True), [1, 2], seed=7, is_done=done)
    alone = _run(_NextIdModel(50, uniform=True), [2], seed=7, is_done=done)
    assert together[1].continuations == alone[0].continuations
    assert together[0].continuations != together[1].continuations
    lengths = {len(row) for r in together for row in r.continuations}
    assert len(lengths) > 1


def test_identical_samples_have_no_semantic_surprisal_or_entropy() -> None:
    same = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    result = semantic_measures(same[:1], same)
    assert (result.s_sem, result.h_sem) == pytest.approx((0.0, 0.0))


def test_orthogonal_samples_have_similarity_one_half() -> None:
    sentence = np.array([[0.0, 0.0, 1.0]])
    samples = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    result = semantic_measures(sentence, samples)
    assert (result.s_sem, result.h_sem) == pytest.approx((math.log(2), math.log(2)))


def _split_at_full_stops(paragraphs: Sequence[str]) -> list[list[Span]]:
    spans: list[list[Span]] = []
    for paragraph in paragraphs:
        cuts = [0] + [i + 1 for i, c in enumerate(paragraph) if c == "."]
        if cuts[-1] != len(paragraph):
            cuts.append(len(paragraph))
        spans.append([(a, b) for a, b in pairwise(cuts)])
    return spans


def test_a_continuation_is_cut_at_its_first_sentence() -> None:
    continuations = ["He ran. She", "\nHe ran\nShe left.", "\n\n"]
    assert first_sentences(continuations, _split_at_full_stops) == ["He ran.", "He ran", ""]


def test_a_paragraph_is_finished_once_text_is_followed_by_a_newline() -> None:
    assert not paragraph_finished("\n\nHe ran")
    assert paragraph_finished("\nHe ran.\nShe")


def test_length_residuals_remove_an_exact_log_length_trend() -> None:
    n_tokens = np.array([2, 5, 9, 20, 40])
    values = 1.5 + 0.7 * np.log(n_tokens) + np.array([0.1, -0.1, 0.0, 0.1, -0.1])
    residuals = length_residuals(2.0 + 3.0 * np.log(n_tokens), n_tokens)
    assert np.abs(residuals).max() < 1e-9
    assert length_residuals(values, n_tokens).mean() == pytest.approx(0.0)


def test_token_measures_alone_match_those_taken_with_samples() -> None:
    alone = measure_and_sample(
        _NextIdModel(32),
        TOKEN_IDS,
        RANGES,
        [1, 2],
        context_tokens=4,
        n_samples=0,
        max_new_tokens=5,
        new_cache=_Cache,
        generators=[],
        is_done=lambda row: False,
        device=torch.device("cpu"),
    )
    with_samples = _run(_NextIdModel(32), [1, 2])
    assert [r.token for r in alone] == [r.token for r in with_samples]
    assert all(r.continuations == [] for r in alone)
