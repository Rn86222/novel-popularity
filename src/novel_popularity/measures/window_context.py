"""Continuations of every sentence that starts in a window, from one read of the window.

Reading ``L`` tokens again for each sentence costs more than sampling a few continuations.
Here a window of ``W`` tokens is read once, and the samples of each sentence attend to its
keys up to the sentence's start, so a context holds between ``L`` and ``W`` tokens.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt
import torch
from transformers import PreTrainedModel
from transformers.cache_utils import Cache, StaticLayer
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from .forward import COMPACT_BELOW
from .shared_context import can_share_context, pick_tokens, uniform_draws

ATTENTION = "window_and_own"
FIRST_SLOTS = 24
"""Steps the samples' own keys are allocated for at first; doubled when they run out."""


# transformers leaves __init_subclass__ unannotated upstream.
class _WindowLayer(StaticLayer):  # type: ignore[no-untyped-call]
    """The window's keys ``(B, heads, W, d)`` and the samples' own ``(B, Q, heads, steps, d)``.

    After the window is read, ``update`` hands itself to :func:`_attend` in place of keys."""

    window: tuple[torch.Tensor, torch.Tensor] | None = None
    own: tuple[torch.Tensor, torch.Tensor]
    steps = 0

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        *args: object,  # noqa: ARG002  # the parent's signature
        **kwargs: object,  # noqa: ARG002
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.window is None:
            self.window = (key_states, value_states)
            return self.window
        slots = self.own[0].shape[3]
        if self.steps == slots:
            self.own = _both(lambda t: torch.cat([t, torch.empty_like(t)], dim=3), self.own)
        for stored, new in zip(self.own, (key_states, value_states), strict=True):
            stored[:, :, :, self.steps] = new.transpose(1, 2)
        self.steps += 1
        return self, self  # type: ignore[return-value]  # read by _attend, not as tensors

    def start_samples(self, n_queries: int) -> None:
        keys, values = self.read_window()
        batch, heads, _, width = keys.shape
        shape = (batch, n_queries, heads, FIRST_SLOTS, width)
        self.own = (keys.new_empty(shape), keys.new_empty(shape))
        # Converted once here rather than at every step; see _attend.
        self.window = (keys.to(torch.promote_types(keys.dtype, torch.float32)), values)

    def read_window(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.window is None:
            raise RuntimeError("the window has not been read yet")
        return self.window

    def keep(self, rows: torch.Tensor, queries: torch.Tensor) -> None:
        self.own = _both(lambda t: t[rows[:, None], queries], self.own)
        window = self.read_window()
        if len(rows) < window[0].shape[0]:
            self.window = _both(lambda t: t[rows], window)

    def get_seq_length(self) -> int:
        return 0

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return query_length, 0


def _both(
    change: Callable[[torch.Tensor], torch.Tensor], pair: tuple[torch.Tensor, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    return change(pair[0]), change(pair[1])


def _attend(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor | _WindowLayer,
    value: torch.Tensor | _WindowLayer,
    attention_mask: torch.Tensor | None,
    scaling: float | None = None,
    **kwargs: object,  # noqa: ARG001  # what models pass to every attention function
) -> tuple[torch.Tensor, None]:
    """Attention of each sample over the window up to its start (``attention_mask`` is true
    where it may not look) and over its own tokens."""
    if isinstance(key, torch.Tensor) and isinstance(value, torch.Tensor):
        return sdpa_attention_forward(module, query, key, value, None, scaling=scaling)
    if not isinstance(key, _WindowLayer) or attention_mask is None or scaling is None:
        raise TypeError("samples need the window's layer, a mask and a scaling")
    window_keys, window_values = key.read_window()
    own_keys, own_values = _both(lambda t: t[:, :, :, : key.steps], key.own)
    # The scores are kept in float32, as inside the fused kernels: rounded to float16 they
    # tripled the error of the probabilities. The weighted sums can stay in the model's dtype.
    exact = window_keys.dtype
    scaled = query.to(exact) * scaling
    to_window = scaled @ window_keys.transpose(2, 3)
    to_window = to_window.masked_fill_(attention_mask, float("-inf"))
    to_own = scaled.transpose(1, 2)[:, :, :, None] @ own_keys.to(exact).transpose(3, 4)
    scores = torch.cat([to_window, to_own[:, :, :, 0].transpose(1, 2)], dim=-1)
    weights = torch.softmax(scores, dim=-1).to(query.dtype)
    n_window = window_keys.shape[2]
    from_window = weights[..., :n_window] @ window_values
    from_own = weights[..., n_window:].transpose(1, 2)[:, :, :, None] @ own_values
    output = from_window + from_own[:, :, :, 0].transpose(1, 2)
    return output.transpose(1, 2), None


ALL_ATTENTION_FUNCTIONS.register(ATTENTION, _attend)


def window_of(
    starts: npt.ArrayLike, context_tokens: int, window_tokens: int
) -> npt.NDArray[np.int64]:
    """Index of the window each sentence is sampled in. Window ``j`` begins at token
    ``j * (W - L)`` and serves the sentences starting ``L`` to ``W`` tokens after that."""
    positions = np.asarray(starts, dtype=np.int64)
    if positions.min() < context_tokens:
        raise ValueError(f"every start needs {context_tokens} tokens before it")
    windows: npt.NDArray[np.int64] = (positions - context_tokens) // (
        window_tokens - context_tokens
    )
    return windows


def sample_in_windows(
    model: PreTrainedModel,
    token_ids: npt.NDArray[np.int32],
    starts: Sequence[int],
    *,
    context_tokens: int,
    window_tokens: int,
    n_samples: int,
    max_new_tokens: int,
    seeds: Sequence[int],
    is_done: Callable[[list[int]], bool],
    device: torch.device,
) -> list[list[list[int]]]:
    """``n_samples`` continuations from each of ``starts``, which must be in text order.

    Samples are drawn as in :func:`~.shared_context.sample_sharing_context`; the windows of
    all ``starts`` are read and sampled together. ``window_tokens`` plus ``max_new_tokens``
    must fit the model's positions.
    """
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1")
    if window_tokens <= context_tokens:
        raise ValueError("window_tokens must exceed context_tokens")
    if len(seeds) != len(starts) * n_samples:
        raise ValueError("one seed per sample")
    if np.any(np.diff(starts) < 0):
        raise ValueError("starts must be in text order")
    if not can_share_context(model):
        raise ValueError("the model has layers other than full attention")
    heads = model.config.get_text_config().num_attention_heads
    if getattr(model.config.get_text_config(), "num_key_value_heads", None) not in (None, heads):
        raise ValueError("key heads shared between query heads are not supported")

    numbers, row_of = np.unique(
        window_of(starts, context_tokens, window_tokens), return_inverse=True
    )
    stride = window_tokens - context_tokens
    windows = np.zeros((len(numbers), window_tokens), dtype=np.int64)
    for row, number in enumerate(numbers):
        # Zeros after the end of the text come after every start, so no sample sees them.
        tokens = token_ids[number * stride : number * stride + window_tokens]
        windows[row, : len(tokens)] = tokens
    offsets = np.asarray(starts) - numbers[row_of] * stride

    # grid[row, query] is the sample drawn there; len(seeds) marks an unused place.
    unused = len(seeds)
    widths = np.bincount(row_of) * n_samples
    grid = np.full((len(numbers), widths.max()), unused, dtype=np.int64)
    begins = np.ones_like(grid)
    samples_row = np.repeat(row_of, n_samples)
    column = np.arange(unused) - np.repeat(np.cumsum(widths) - widths, widths)
    grid[samples_row, column] = np.arange(unused)
    begins[samples_row, column] = np.repeat(offsets, n_samples)

    drawn: list[list[int]] = [[] for _ in range(unused)]
    finished = np.zeros(unused + 1, dtype=bool)
    finished[unused] = True
    uniforms = uniform_draws(seeds, max_new_tokens, device)
    uniforms = torch.cat([uniforms, uniforms.new_zeros(1, max_new_tokens)])
    layers = [_WindowLayer(1) for _ in range(model.config.get_text_config().num_hidden_layers)]
    cache = Cache(layers=[*layers])
    positions = torch.arange(window_tokens, device=device)
    previous = model.config._attn_implementation
    model.config._attn_implementation = ATTENTION
    try:
        with torch.inference_mode():
            hidden = model.base_model(
                input_ids=torch.from_numpy(windows).to(device),
                past_key_values=cache,
                use_cache=True,
                position_ids=positions[None],
            ).last_hidden_state
            for layer in layers:
                layer.start_samples(grid.shape[1])
            begin = torch.as_tensor(begins, device=device)
            before = (begin - 1)[..., None].expand(-1, -1, hidden.shape[-1])
            # transformers leaves get_output_embeddings unannotated upstream.
            head = model.get_output_embeddings()  # type: ignore[no-untyped-call]
            logits = head(hidden.gather(1, before))
            del hidden
            for step in range(max_new_tokens):
                picks = pick_tokens(logits, uniforms[torch.as_tensor(grid, device=device), step])
                for sample, token in zip(
                    grid.ravel().tolist(), picks.ravel().tolist(), strict=True
                ):
                    if not finished[sample]:
                        drawn[sample].append(token)
                        finished[sample] = is_done(drawn[sample])
                if finished.all() or step == max_new_tokens - 1:
                    break
                done = finished[grid]
                live = np.flatnonzero(~done.all(axis=1))
                width = int((~done).sum(axis=1).max())
                if len(live) * width <= COMPACT_BELOW * grid.size:
                    order = np.argsort(done[live], axis=1, kind="stable")[:, :width]
                    grid = grid[live[:, None], order]
                    rows = torch.as_tensor(live, device=device)
                    queries = torch.as_tensor(order, device=device)
                    picks, begin = picks[rows[:, None], queries], begin[rows[:, None], queries]
                    for layer in layers:
                        layer.keep(rows, queries)
                logits = model(
                    input_ids=picks,
                    past_key_values=cache,
                    use_cache=True,
                    attention_mask=(positions >= begin[..., None])[:, None],
                    position_ids=begin + step,
                ).logits
    finally:
        model.config._attn_implementation = previous
    return [drawn[s * n_samples : (s + 1) * n_samples] for s in range(len(starts))]
