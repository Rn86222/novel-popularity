"""Surprisal and entropy adjusted by semantic similarity, from sampled continuations
(docs/research-plan.md)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from novel_popularity.corpus.prose import Span

Embeddings = npt.NDArray[np.float64]
"""``(n, d)`` unit-norm sentence embeddings."""


def similarity(left: Embeddings, right: Embeddings) -> npt.NDArray[np.float64]:
    """``z = (1 + cos) / 2`` between every row of ``left`` and every row of ``right``."""
    result: npt.NDArray[np.float64] = (1.0 + left @ right.T) / 2.0
    return result


def semantic_surprisal(z_to_samples: npt.NDArray[np.float64]) -> float:
    """``-log`` of the mean similarity of the sentence to the sampled continuations."""
    return float(-np.log(z_to_samples.mean()))


def semantic_entropy(z_among_samples: npt.NDArray[np.float64]) -> float:
    """Mean over samples of the same estimate against the other samples."""
    k = z_among_samples.shape[0]
    if k < 2:
        raise ValueError("semantic entropy needs at least two samples")
    off_diagonal = z_among_samples.sum(axis=1) - np.diag(z_among_samples)
    return float(np.mean(-np.log(off_diagonal / (k - 1))))


@dataclass(frozen=True)
class SemanticMeasures:
    s_sem: float
    h_sem: float


def semantic_measures(sentence: Embeddings, samples: Embeddings) -> SemanticMeasures:
    """``sentence`` is ``(1, d)``, ``samples`` is ``(K, d)``."""
    return SemanticMeasures(
        s_sem=semantic_surprisal(similarity(sentence, samples)[0]),
        h_sem=semantic_entropy(similarity(samples, samples)),
    )


def measures_of_samples(
    z_sentence: npt.NDArray[np.float64], z_samples: npt.NDArray[np.float64], samples: Sequence[int]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """``S_sem`` and ``H_sem`` of ``n`` sentences from only the continuations ``samples``.

    ``z_sentence`` is ``(n, K)``; ``z_samples`` is ``(n, K (K - 1) / 2)``, the similarities
    between continuations ``j < k`` in the order of ``np.triu_indices(K, 1)``.
    """
    n, n_samples = z_sentence.shape
    upper = np.triu_indices(n_samples, 1)
    if z_samples.shape != (n, len(upper[0])):
        raise ValueError("z_samples does not hold every pair of the continuations")
    if len(samples) < 2:
        raise ValueError("semantic entropy needs at least two samples")
    among = np.zeros((n, n_samples, n_samples))
    among[:, upper[0], upper[1]] = z_samples
    among += among.transpose(0, 2, 1)
    chosen = list(samples)
    to_others = among[np.ix_(range(n), chosen, chosen)].sum(axis=2) / (len(chosen) - 1)
    return -np.log(z_sentence[:, chosen].mean(axis=1)), -np.log(to_others).mean(axis=1)


Splitter = Callable[[Sequence[str]], list[list[Span]]]
"""Sentence spans within each paragraph, as :class:`~novel_popularity.corpus.SaTSegmenter`."""


def first_sentences(continuations: Sequence[str], splitter: Splitter) -> list[str]:
    """The first sentence of each continuation; all of its first paragraph if none ends in
    it. One call to ``splitter`` for all of them."""
    paragraphs = [
        next((line for line in text.split("\n") if line.strip()), "") for text in continuations
    ]
    filled = [k for k, paragraph in enumerate(paragraphs) if paragraph]
    spans = splitter([paragraphs[k] for k in filled]) if filled else []
    result = [""] * len(paragraphs)
    for k, paragraph_spans in zip(filled, spans, strict=True):
        start, end = paragraph_spans[0]
        result[k] = paragraphs[k][start:end]
    return result


def paragraph_finished(continuation: str) -> bool:
    """Whether a newline follows text, so :func:`first_sentence` reads nothing after it."""
    return "\n" in continuation.lstrip()


def sample_seed(seed: int, text_id: int, sentence: int, sample: int) -> int:
    """A seed for one sampled continuation, so a resumed run draws the same ones."""
    entropy = [seed, text_id, sentence, sample]
    state = np.random.SeedSequence(entropy).generate_state(1, dtype=np.uint64)
    return int(state[0] >> np.uint64(1))


class SentenceEmbedder:
    """A Sentence Transformers model, used as its configuration says (pooling, normalisation,
    default prompt), with the result normalised to unit length."""

    def __init__(self, model_id: str, *, revision: str, device: str, batch_size: int) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_id, revision=revision, device=device)
        self._batch_size = batch_size
        self.settings: dict[str, object] = {
            "embedder": model_id,
            "embedder_revision": revision,
            "embedder_modules": [repr(module) for module in self._model],
            "embedder_default_prompt": self._model.default_prompt_name,
            "embedder_max_seq_length": self._model.max_seq_length,
        }

    def __call__(self, sentences: Sequence[str]) -> Embeddings:
        embedded = self._model.encode(
            list(sentences),
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(embedded, dtype=np.float64)
