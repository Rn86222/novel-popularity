"""Continuations sampled while all samples of a sentence attend to one copy of its context
(docs/research-plan.md)."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt
import torch
from transformers import PreTrainedModel
from transformers.cache_utils import Cache, StaticLayer

from .forward import COMPACT_BELOW


# transformers leaves __init_subclass__ unannotated upstream.
class _FilledLayer(StaticLayer):  # type: ignore[no-untyped-call]
    """Preallocated like its parent, but attention sees only the filled slots."""

    filled = 0

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        *args: object,  # noqa: ARG002  # the parent's signature
        **kwargs: object,  # noqa: ARG002
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        keys, values = self._stored()
        end = self.filled + key_states.shape[2]
        keys[:, :, self.filled : end] = key_states
        values[:, :, self.filled : end] = value_states
        self.filled = end
        return keys[:, :, :end], values[:, :, :end]

    def get_seq_length(self) -> int:
        return self.filled

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return self.filled + query_length, 0

    def keep_rows(self, rows: torch.Tensor) -> None:
        keys, values = self._stored()
        self.keys, self.values = keys[rows], values[rows]

    def _stored(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.keys is None or self.values is None:
            raise RuntimeError("the cache holds nothing yet")
        return self.keys, self.values


def can_share_context(model: PreTrainedModel) -> bool:
    """Whether every layer is full attention: a recurrent state or a sliding window cannot be
    split between samples by an attention mask."""
    layer_types = getattr(model.config.get_text_config(), "layer_types", None)
    return layer_types is None or set(layer_types) == {"full_attention"}


def sample_sharing_context(
    model: PreTrainedModel,
    token_ids: npt.NDArray[np.int32],
    starts: Sequence[int],
    *,
    context_tokens: int,
    n_samples: int,
    max_new_tokens: int,
    seeds: Sequence[int],
    is_done: Callable[[list[int]], bool],
    device: torch.device,
) -> list[list[list[int]]]:
    """``n_samples`` continuations of the ``context_tokens`` tokens before each of ``starts``.

    One batch row holds a sentence: its context, then the tokens of all its samples, which a
    mask keeps from seeing each other. Each step therefore reads the context once per
    sentence. Samples are drawn at temperature 1, sample ``s * n_samples + k`` from
    ``seeds[s * n_samples + k]``, and a sample stops when ``is_done`` says so or at
    ``max_new_tokens``.
    """
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1")
    if len(seeds) != len(starts) * n_samples:
        raise ValueError("one seed per sample")
    if min(starts) < context_tokens:
        raise ValueError(f"every start needs {context_tokens} tokens before it")
    if not can_share_context(model):
        raise ValueError("the model has layers other than full attention")
    ids = torch.from_numpy(token_ids.astype(np.int64))
    contexts = torch.stack([ids[start - context_tokens : start] for start in starts]).to(device)
    uniforms = uniform_draws(seeds, max_new_tokens, device).view(
        len(starts), n_samples, max_new_tokens
    )

    layers = [
        _FilledLayer(context_tokens + n_samples * (max_new_tokens - 1))
        for _ in range(model.config.get_text_config().num_hidden_layers)
    ]
    cache = Cache(layers=[*layers])
    drawn: list[list[list[int]]] = [[[] for _ in range(n_samples)] for _ in starts]
    finished = np.zeros((len(starts), n_samples), dtype=bool)
    # Batch row -> sentence, and (batch row, query) -> sample.
    sentences = np.arange(len(starts))
    samples = np.tile(np.arange(n_samples), (len(starts), 1))
    owners = torch.zeros((len(starts), 0), dtype=torch.long, device=device)
    with torch.inference_mode():
        logits = model(
            input_ids=contexts, past_key_values=cache, use_cache=True, logits_to_keep=1
        ).logits.expand(-1, n_samples, -1)
        for step in range(max_new_tokens):
            rows = torch.as_tensor(sentences, device=device)[:, None]
            picks = pick_tokens(
                logits, uniforms[rows, torch.as_tensor(samples, device=device), step]
            )
            for row, tokens in enumerate(picks.tolist()):
                for query, token in enumerate(tokens):
                    s, k = sentences[row], samples[row, query]
                    if not finished[s, k]:
                        drawn[s][k].append(token)
                        finished[s, k] = is_done(drawn[s][k])
            if finished.all() or step == max_new_tokens - 1:
                break

            live = ~finished[sentences].all(axis=1)
            if live.sum() <= COMPACT_BELOW * len(sentences):
                keep = torch.as_tensor(np.flatnonzero(live), device=device)
                for layer in layers:
                    layer.keep_rows(keep)
                sentences, samples = sentences[live], samples[live]
                picks, owners = picks[keep], owners[keep]
            # Unfinished samples first; finished ones only pad rows to the widest.
            done = np.take_along_axis(finished[sentences], samples, axis=1)
            width = int((~done).sum(axis=1).max())
            order = np.argsort(done, axis=1, kind="stable")[:, :width]
            samples = np.take_along_axis(samples, order, axis=1)
            picks = picks.gather(1, torch.as_tensor(order, device=device))

            queries = torch.as_tensor(samples, device=device)
            owners = torch.cat([owners, queries], dim=1)
            own = owners[:, None, :] == queries[:, :, None]
            context = own.new_ones((*queries.shape, context_tokens))
            logits = model(
                input_ids=picks,
                past_key_values=cache,
                use_cache=True,
                attention_mask=torch.cat([context, own], dim=2)[:, None],
                position_ids=torch.full_like(picks, context_tokens + step),
            ).logits
    return drawn


def uniform_draws(seeds: Sequence[int], n_steps: int, device: torch.device) -> torch.Tensor:
    """``(len(seeds), n_steps)``, drawn before sampling so that a sample does not depend on when
    the others finish."""
    rows = [
        torch.rand(n_steps, dtype=torch.float64, generator=torch.Generator().manual_seed(seed))
        for seed in seeds
    ]
    return torch.stack(rows).to(device)


def pick_tokens(logits: torch.Tensor, uniforms: torch.Tensor) -> torch.Tensor:
    """The token at which each cumulative distribution passes its uniform draw. Accumulated in
    float64: float32 would lose the rare tokens at the end of the vocabulary."""
    cumulative = torch.softmax(logits.double(), dim=-1).cumsum(dim=-1)
    target = uniforms[..., None] * cumulative[..., -1:]
    picks = torch.searchsorted(cumulative, target, right=True).squeeze(-1)
    return picks.clamp(max=logits.shape[-1] - 1)
