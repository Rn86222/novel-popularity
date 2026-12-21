"""One pass over each sentence's context for both its token measures and its sampled
continuations (docs/research-plan.md)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt
import torch

from .selection import TokenRanges
from .token import TokenMeasures, summarise, token_surprisal_and_entropy


class CausalLM(Protocol):
    """A Hugging Face causal LM."""

    def __call__(self, **kwargs: object) -> object: ...


class KVCache(Protocol):
    """The parts of a Hugging Face ``Cache`` used here."""

    def crop(self, tokens_to_remove: int) -> None: ...
    def batch_repeat_interleave(self, repeats: int) -> None: ...
    def batch_select_indices(self, indices: torch.Tensor) -> None: ...


@dataclass(frozen=True)
class SentenceResult:
    token: TokenMeasures
    continuations: list[list[int]]
    """Token ids of each sampled continuation, up to where ``is_done`` stopped it."""


def measure_and_sample(
    model: CausalLM,
    token_ids: npt.NDArray[np.int32],
    ranges: TokenRanges,
    sentences: Sequence[int],
    *,
    context_tokens: int,
    n_samples: int,
    max_new_tokens: int,
    generators: Sequence[torch.Generator],
    is_done: Callable[[list[int]], bool],
    device: torch.device,
) -> list[SentenceResult]:
    """Token measures of ``sentences`` and ``n_samples`` continuations of each one's context.

    Each context is read once: the cache of that read is cut back to the context and
    copied for the samples. Samples are drawn at temperature 1, each sentence's from its own
    generator, and a sample stops when ``is_done`` says so or at ``max_new_tokens``.
    """
    if len(generators) != len(sentences):
        raise ValueError("one generator per sentence")
    ids = torch.from_numpy(token_ids.astype(np.int64))
    pieces = []
    for i in sentences:
        if ranges[i, 0] < context_tokens:
            raise ValueError(f"sentence {i} has fewer than {context_tokens} tokens before it")
        if ranges[i, 1] == ranges[i, 0]:
            raise ValueError(f"sentence {i} owns no tokens")
        pieces.append(ids[ranges[i, 0] - context_tokens : ranges[i, 1]])
    width = max(len(piece) for piece in pieces)
    padded = torch.zeros((len(pieces), width), dtype=torch.int64)
    mask = torch.zeros((len(pieces), width), dtype=torch.int64)
    for row, piece in enumerate(pieces):
        padded[row, : len(piece)] = piece
        mask[row, : len(piece)] = 1

    # Every row starts with its context, so the logits from the context's last position on
    # share one slice; position 0 of that slice predicts the sentence's first token.
    keep = torch.arange(context_tokens - 1, width - 1, device=device)
    with torch.inference_mode():
        output = model(
            input_ids=padded.to(device),
            attention_mask=mask.to(device),
            logits_to_keep=keep,
            use_cache=True,
        )
    logits: torch.Tensor = output.logits  # type: ignore[attr-defined]  # HF ModelOutput
    cache: KVCache = output.past_key_values  # type: ignore[attr-defined]
    token = []
    for row, piece in enumerate(pieces):
        n_tokens = len(piece) - context_tokens
        surprisal, entropy = token_surprisal_and_entropy(
            logits[row, :n_tokens], piece[context_tokens:].to(device)
        )
        token.append(summarise(surprisal, entropy))

    # Positions after the context are only padding or the sentence itself.
    if width > context_tokens:
        cache.crop(-(width - context_tokens))
    cache.batch_repeat_interleave(n_samples)
    probs = torch.softmax(logits[:, 0].float(), dim=-1).repeat_interleave(n_samples, dim=0)
    drawn = _sample(model, cache, probs, n_samples, max_new_tokens, generators, is_done, device)
    return [
        SentenceResult(token=t, continuations=drawn[s * n_samples : (s + 1) * n_samples])
        for s, t in enumerate(token)
    ]


def _sample(
    model: CausalLM,
    cache: KVCache,
    probs: torch.Tensor,
    n_samples: int,
    max_new_tokens: int,
    generators: Sequence[torch.Generator],
    is_done: Callable[[list[int]], bool],
    device: torch.device,
) -> list[list[int]]:
    drawn: list[list[int]] = [[] for _ in range(probs.shape[0])]
    active = list(range(probs.shape[0]))
    for step in range(max_new_tokens):
        tokens = torch.empty(len(active), dtype=torch.int64, device=device)
        for sentence, generator in enumerate(generators):
            rows = [k for k, row in enumerate(active) if row // n_samples == sentence]
            if rows:
                index = torch.tensor(rows, device=device)
                tokens[index] = torch.multinomial(probs[index], 1, generator=generator).squeeze(-1)
        for k, row in enumerate(active):
            drawn[row].append(int(tokens[k]))
        still = [k for k, row in enumerate(active) if not is_done(drawn[row])]
        if not still or step == max_new_tokens - 1:
            break
        if len(still) < len(active):
            kept = torch.tensor(still, device=device)
            cache.batch_select_indices(kept)
            tokens = tokens[kept]
            active = [active[k] for k in still]
        with torch.inference_mode():
            output = model(input_ids=tokens.unsqueeze(-1), past_key_values=cache, use_cache=True)
        probs = torch.softmax(output.logits[:, -1].float(), dim=-1)  # type: ignore[attr-defined]
    return drawn
