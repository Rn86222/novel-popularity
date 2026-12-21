"""One pass over each sentence's context for both its token measures and its sampled
continuations (docs/research-plan.md)."""

from __future__ import annotations

import copy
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

    Each context is read once and its cache copied: one copy reads on through the sentence,
    the other is repeated for the samples. Samples are drawn at temperature 1, each sentence's
    from its own generator, and a sample stops when ``is_done`` says so or at
    ``max_new_tokens``.
    """
    if len(generators) != len(sentences):
        raise ValueError("one generator per sentence")
    ids = torch.from_numpy(token_ids.astype(np.int64))
    for i in sentences:
        if ranges[i, 0] < context_tokens:
            raise ValueError(f"sentence {i} has fewer than {context_tokens} tokens before it")
        if ranges[i, 1] == ranges[i, 0]:
            raise ValueError(f"sentence {i} owns no tokens")
    contexts = torch.stack([ids[ranges[i, 0] - context_tokens : ranges[i, 0]] for i in sentences])
    targets = [ids[ranges[i, 0] : ranges[i, 1]] for i in sentences]

    with torch.inference_mode():
        read = model(input_ids=contexts.to(device), use_cache=True, logits_to_keep=1)
    first: torch.Tensor = read.logits[:, -1]  # type: ignore[attr-defined]  # HF ModelOutput
    cache: KVCache = read.past_key_values  # type: ignore[attr-defined]

    token = _token_measures(model, copy.deepcopy(cache), first, targets, context_tokens, device)
    cache.batch_repeat_interleave(n_samples)
    probs = torch.softmax(first.float(), dim=-1).repeat_interleave(n_samples, dim=0)
    drawn = _sample(model, cache, probs, n_samples, max_new_tokens, generators, is_done, device)
    return [
        SentenceResult(token=t, continuations=drawn[s * n_samples : (s + 1) * n_samples])
        for s, t in enumerate(token)
    ]


def _token_measures(
    model: CausalLM,
    cache: KVCache,
    first: torch.Tensor,
    targets: list[torch.Tensor],
    context_tokens: int,
    device: torch.device,
) -> list[TokenMeasures]:
    """Read each sentence after its context; ``first`` predicts each sentence's first token."""
    width = max(len(target) for target in targets)
    padded = torch.zeros((len(targets), width), dtype=torch.int64)
    mask = torch.ones((len(targets), context_tokens + width), dtype=torch.int64)
    for row, target in enumerate(targets):
        padded[row, : len(target)] = target
        mask[row, context_tokens + len(target) :] = 0
    with torch.inference_mode():
        output = model(
            input_ids=padded.to(device),
            attention_mask=mask.to(device),
            past_key_values=cache,
            use_cache=True,
        )
    logits: torch.Tensor = output.logits  # type: ignore[attr-defined]
    results = []
    for row, target in enumerate(targets):
        predicting = torch.cat([first[row : row + 1], logits[row, : len(target) - 1]])
        surprisal, entropy = token_surprisal_and_entropy(predicting, target.to(device))
        results.append(summarise(surprisal, entropy))
    return results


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
