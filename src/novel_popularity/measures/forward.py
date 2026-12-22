"""Continuations sampled from the language model after each sentence's context
(docs/research-plan.md)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Final, Protocol

import numpy as np
import numpy.typing as npt
import torch

COMPACT_BELOW: Final = 0.75
"""Finished samples leave the batch once the unfinished fall to this share of it: each
removal copies the whole cache, so removing one sample at a time costs more than it saves."""


class CausalLM(Protocol):
    """A Hugging Face causal LM."""

    def __call__(self, **kwargs: object) -> object: ...


class KVCache(Protocol):
    """A Hugging Face ``Cache``; its layers are reshaped here by batch row."""

    @property
    def layers(self) -> Sequence[object]: ...


def sample_continuations(
    model: CausalLM,
    token_ids: npt.NDArray[np.int32],
    starts: Sequence[int],
    *,
    context_tokens: int,
    n_samples: int,
    max_new_tokens: int,
    new_cache: Callable[[], KVCache],
    generators: Sequence[torch.Generator],
    is_done: Callable[[list[int]], bool],
    device: torch.device,
) -> list[list[list[int]]]:
    """``n_samples`` continuations of the ``context_tokens`` tokens before each of ``starts``.

    Each context is read once into ``new_cache()``, which is then repeated for the samples.
    Samples are drawn at temperature 1, sample ``s * n_samples + k`` from
    ``generators[s * n_samples + k]``, and a sample stops when ``is_done`` says so or at
    ``max_new_tokens``. ``new_cache()`` must hold the context plus ``max_new_tokens``.
    """
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1")
    if len(generators) != len(starts) * n_samples:
        raise ValueError("one generator per sample")
    if min(starts) < context_tokens:
        raise ValueError(f"every start needs {context_tokens} tokens before it")
    ids = torch.from_numpy(token_ids.astype(np.int64))
    contexts = torch.stack([ids[start - context_tokens : start] for start in starts])

    cache = new_cache()
    with torch.inference_mode():
        read = model(
            input_ids=contexts.to(device), past_key_values=cache, use_cache=True, logits_to_keep=1
        )
    first: torch.Tensor = read.logits[:, -1]  # type: ignore[attr-defined]  # HF ModelOutput
    _repeat_rows(cache, n_samples)
    probs = torch.softmax(first.float(), dim=-1).repeat_interleave(n_samples, dim=0)
    drawn = _sample(model, cache, probs, max_new_tokens, generators, is_done)
    return [drawn[s * n_samples : (s + 1) * n_samples] for s in range(len(starts))]


def _sample(
    model: CausalLM,
    cache: KVCache,
    probs: torch.Tensor,
    max_new_tokens: int,
    generators: Sequence[torch.Generator],
    is_done: Callable[[list[int]], bool],
) -> list[list[int]]:
    """Each sample draws from its own generator at every step it stays in the batch, so its
    tokens do not depend on when the others finish."""
    n_rows = probs.shape[0]
    drawn: list[list[int]] = [[] for _ in range(n_rows)]
    finished = [False] * n_rows
    present = list(range(n_rows))
    for step in range(max_new_tokens):
        picks = torch.cat(
            [
                torch.multinomial(probs[k : k + 1], 1, generator=generators[row])
                for k, row in enumerate(present)
            ]
        )
        for row, token in zip(present, picks.squeeze(-1).tolist(), strict=True):
            if not finished[row]:
                drawn[row].append(int(token))
                finished[row] = is_done(drawn[row])
        if all(finished) or step == max_new_tokens - 1:
            break
        unfinished = [k for k, row in enumerate(present) if not finished[row]]
        if len(unfinished) <= COMPACT_BELOW * len(present):
            keep = torch.tensor(unfinished, device=picks.device)
            _keep_rows(cache, keep)
            picks = picks[keep]
            present = [present[k] for k in unfinished]
        with torch.inference_mode():
            output = model(input_ids=picks, past_key_values=cache, use_cache=True)
        probs = torch.softmax(output.logits[:, -1].float(), dim=-1)  # type: ignore[attr-defined]
    return drawn


def _repeat_rows(cache: KVCache, repeats: int) -> None:
    """Repeat each batch row ``repeats`` times in place, keeping the rows' order."""
    for layer in cache.layers:
        _reshape(layer, lambda t: t.repeat_interleave(repeats, dim=0))


def _keep_rows(cache: KVCache, rows: torch.Tensor) -> None:
    for layer in cache.layers:
        _reshape(layer, lambda t: t[rows])


def _reshape(layer: object, change: Callable[[torch.Tensor], torch.Tensor]) -> None:
    """Apply ``change`` to every batch-first tensor a cache layer holds: keys and values of
    attention layers, conv and recurrent states of linear-attention layers. Hugging Face's
    static layers have no batch reshaping of their own, so this works on the tensors."""
    for name in ("keys", "values"):
        tensor = getattr(layer, name, None)
        if isinstance(tensor, torch.Tensor):
            setattr(layer, name, change(tensor))
    for name in ("conv_states", "recurrent_states"):
        states = getattr(layer, name, None)
        if isinstance(states, dict):
            for index, state in states.items():
                if isinstance(state, torch.Tensor):
                    states[index] = change(state)
    keys = getattr(layer, "keys", None)
    if hasattr(layer, "batch_size") and isinstance(keys, torch.Tensor):
        layer.batch_size = keys.shape[0]
