"""Semantic surprisal and entropy, and cutting continuations to a sentence."""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise

import numpy as np
import pytest

from novel_popularity.corpus.prose import Span
from novel_popularity.measures import (
    first_sentences,
    measures_of_samples,
    paragraph_finished,
    semantic_measures,
    similarity,
)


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


def test_measures_of_chosen_samples_match_measuring_only_those() -> None:
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(3, 7, 5))
    vectors /= np.linalg.norm(vectors, axis=-1, keepdims=True)
    sentences, samples = vectors[:, :1], vectors[:, 1:]
    z_sentence = np.stack([similarity(a, b)[0] for a, b in zip(sentences, samples, strict=True)])
    z_samples = np.stack([similarity(b, b)[np.triu_indices(6, 1)] for b in samples])
    for chosen in ([0, 1, 2], [3, 5], list(range(6))):
        s_sem, h_sem = measures_of_samples(z_sentence, z_samples, chosen)
        expected = [
            semantic_measures(a, b[chosen]) for a, b in zip(sentences, samples, strict=True)
        ]
        assert s_sem == pytest.approx([e.s_sem for e in expected])
        assert h_sem == pytest.approx([e.h_sem for e in expected])
