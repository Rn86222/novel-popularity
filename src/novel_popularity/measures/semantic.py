"""Surprisal and entropy adjusted by semantic similarity, from sampled continuations
(docs/research-plan.md)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt
import torch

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


Splitter = Callable[[Sequence[str]], list[list[Span]]]
"""Sentence spans within each paragraph, as :class:`~novel_popularity.corpus.SaTSegmenter`."""


def first_sentence(continuation: str, splitter: Splitter) -> str:
    """The first sentence of a continuation; all of its first paragraph if none ends in it."""
    paragraph = next((line for line in continuation.split("\n") if line.strip()), "")
    if not paragraph:
        return ""
    spans = splitter([paragraph])[0]
    start, end = spans[0]
    return paragraph[start:end]


class StepLM(Protocol):
    def __call__(
        self, *, input_ids: torch.Tensor, past_key_values: object, use_cache: bool
    ) -> object: ...


def sample_continuations(
    model: StepLM,
    context: torch.Tensor,
    *,
    n_samples: int,
    max_new_tokens: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """``(n_samples, max_new_tokens)`` tokens drawn from the model itself, temperature 1."""
    input_ids = context.unsqueeze(0).expand(n_samples, -1)
    past: object = None
    drawn: list[torch.Tensor] = []
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            output = model(input_ids=input_ids, past_key_values=past, use_cache=True)
            past = output.past_key_values  # type: ignore[attr-defined]  # HF ModelOutput
            logits: torch.Tensor = output.logits[:, -1]  # type: ignore[attr-defined]
            probs = torch.softmax(logits.float(), dim=-1)
            input_ids = torch.multinomial(probs, 1, generator=generator)
            drawn.append(input_ids)
    return torch.cat(drawn, dim=1)


def sample_seed(seed: int, text_id: int, sentence: int) -> int:
    """A seed for one sentence's samples, so a resumed run draws the same ones."""
    state = np.random.SeedSequence([seed, text_id, sentence]).generate_state(1, dtype=np.uint64)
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
