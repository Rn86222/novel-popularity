"""End-to-end checks against a real model.

Deselected by default (see ``addopts`` in pyproject.toml) because they download
weights and need a GPU. Run with ``rye run test -m gpu``.

The assertions are behavioural and model-agnostic: they check that surprisal
responds to context the way information content must, not that any particular
number comes out.
"""

import numpy as np
import pytest

from novel_popularity.surprisal import HFSurprisalScorer

pytestmark = pytest.mark.gpu

MODEL = "Qwen/Qwen3-1.7B-Base"
WINDOW_SIZE = 512
CONTEXT_PREFIX = 128

SENTENCE = "The lighthouse keeper counted the ships that passed the harbour each morning."


@pytest.fixture(scope="module")
def scorer() -> HFSurprisalScorer:
    return HFSurprisalScorer(MODEL, window_size=WINDOW_SIZE, context_prefix=CONTEXT_PREFIX)


def test_scoring_is_deterministic(scorer: HFSurprisalScorer) -> None:
    first = scorer.score(SENTENCE).surprisal
    second = scorer.score(SENTENCE).surprisal
    np.testing.assert_array_equal(first[1:], second[1:])


def test_shuffled_text_is_more_surprising_than_natural_text(
    scorer: HFSurprisalScorer,
) -> None:
    rng = np.random.default_rng(0)
    shuffled = " ".join(rng.permutation(SENTENCE.split()))
    natural_mean = np.nanmean(scorer.score(SENTENCE).surprisal)
    shuffled_mean = np.nanmean(scorer.score(shuffled).surprisal)
    assert shuffled_mean > natural_mean


def test_repetition_drives_surprisal_down(scorer: HFSurprisalScorer) -> None:
    doc = scorer.score((SENTENCE + " ") * 20)
    half = doc.n_tokens // 2
    assert np.nanmean(doc.surprisal[half:]) < np.nanmean(doc.surprisal[1:half])


def test_every_token_past_the_first_is_scored_across_window_boundaries(
    scorer: HFSurprisalScorer,
) -> None:
    doc = scorer.score((SENTENCE + " ") * 400)
    assert doc.n_tokens > WINDOW_SIZE * 3, "text must be long enough to need several windows"
    assert np.isnan(doc.surprisal[0])
    assert not np.isnan(doc.surprisal[1:]).any()
    assert (doc.scored >= 0).all(), "surprisal is -log of a probability and cannot be negative"


def test_metadata_records_the_resolved_commit(scorer: HFSurprisalScorer) -> None:
    metadata = scorer.metadata
    assert metadata.revision != "main"
    assert len(metadata.revision) == 40
    assert metadata.window_size == WINDOW_SIZE
    assert metadata.context_prefix == CONTEXT_PREFIX
