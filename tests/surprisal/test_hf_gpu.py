"""Checks against a real model; needs a GPU (``rye run test -m gpu``)."""

import numpy as np
import pytest
import torch

from novel_popularity.surprisal import HFSurprisalScorer

pytestmark = pytest.mark.gpu

MODEL = "llm-jp/llm-jp-3-1.8b"
WINDOW_SIZE = 512
CONTEXT_PREFIX = 128

SENTENCE = "The lighthouse keeper counted the ships that passed the harbour each morning."


@pytest.fixture(scope="module")
def scorer() -> HFSurprisalScorer:
    return HFSurprisalScorer(
        MODEL, window_size=WINDOW_SIZE, context_prefix=CONTEXT_PREFIX, preprocessing="test"
    )


def test_scoring_is_deterministic(scorer: HFSurprisalScorer) -> None:
    first = scorer.score(SENTENCE).surprisal
    second = scorer.score(SENTENCE).surprisal
    np.testing.assert_array_equal(first[1:], second[1:])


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


def test_windows_scored_in_batches_match_one_at_a_time() -> None:
    # In float32; bfloat16 kernels differ with the batch shape by up to 0.13 nats.
    single, batched = (
        HFSurprisalScorer(
            MODEL,
            window_size=WINDOW_SIZE,
            context_prefix=CONTEXT_PREFIX,
            batch_size=size,
            dtype=torch.float32,
            preprocessing="test",
        )
        for size in (1, 4)
    )
    text = (SENTENCE + " ") * 400
    np.testing.assert_allclose(
        batched.score(text).scored, single.score(text).scored, rtol=0, atol=1e-3
    )
