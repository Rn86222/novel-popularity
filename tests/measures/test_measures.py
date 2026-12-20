from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from novel_popularity.corpus.prose import Span
from novel_popularity.measures import (
    first_sentence,
    first_with_full_context,
    length_residuals,
    measure_sentences,
    positions,
    sample_continuations,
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


class _NextIdModel:
    """Predicts ``id + 1`` almost surely, so only correctly aligned targets are cheap."""

    def __init__(self, vocab: int) -> None:
        self.vocab = vocab

    def __call__(
        self, *, input_ids: torch.Tensor, attention_mask: torch.Tensor, logits_to_keep: torch.Tensor
    ) -> SimpleNamespace:
        logits = torch.full((*input_ids.shape, self.vocab), -30.0)
        logits.scatter_(-1, ((input_ids + 1) % self.vocab).unsqueeze(-1), 30.0)
        return SimpleNamespace(logits=logits[:, logits_to_keep])


def test_sentence_measures_line_up_context_and_targets_across_a_padded_batch() -> None:
    token_ids = np.arange(20, dtype=np.int32)
    ranges = np.array([[0, 4], [4, 7], [7, 15], [15, 20]])
    results = measure_sentences(
        _NextIdModel(32),
        token_ids,
        ranges,
        [1, 2, 3],
        context_tokens=4,
        batch_size=2,
        device=torch.device("cpu"),
    )
    assert [r.n_tokens for r in results] == [3, 8, 5]
    assert all(r.s_tok < 1e-6 for r in results)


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
    assert first_sentence("He ran. She", _split_at_full_stops) == "He ran."
    assert first_sentence("\nHe ran\nShe left.", _split_at_full_stops) == "He ran"


class _UniformStepModel:
    def __call__(
        self, *, input_ids: torch.Tensor, past_key_values: object, use_cache: bool
    ) -> SimpleNamespace:
        logits = torch.zeros(input_ids.shape[0], input_ids.shape[1], 50)
        return SimpleNamespace(logits=logits, past_key_values=None)


def test_samples_are_reproducible_from_the_generator_seed() -> None:
    def draw(seed: int) -> torch.Tensor:
        return sample_continuations(
            _UniformStepModel(),
            torch.tensor([1, 2, 3]),
            n_samples=4,
            max_new_tokens=6,
            generator=torch.Generator().manual_seed(seed),
        )

    assert draw(7).shape == (4, 6)
    assert torch.equal(draw(7), draw(7))
    assert not torch.equal(draw(7), draw(8))


def test_length_residuals_remove_an_exact_log_length_trend() -> None:
    n_tokens = np.array([2, 5, 9, 20, 40])
    values = 1.5 + 0.7 * np.log(n_tokens) + np.array([0.1, -0.1, 0.0, 0.1, -0.1])
    residuals = length_residuals(2.0 + 3.0 * np.log(n_tokens), n_tokens)
    assert np.abs(residuals).max() < 1e-9
    assert length_residuals(values, n_tokens).mean() == pytest.approx(0.0)
