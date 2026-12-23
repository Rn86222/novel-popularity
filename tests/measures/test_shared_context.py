"""Samples sharing one context against sequences computed one at a time without a cache."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from novel_popularity.measures import sample_in_windows, sample_sharing_context

VOCAB, CONTEXT, SAMPLES, MAX_NEW = 40, 16, 4, 20


def _model() -> GPTNeoXForCausalLM:
    torch.manual_seed(0)
    config = GPTNeoXConfig(
        vocab_size=VOCAB,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
    )
    # transformers leaves the constructor and eval() unannotated upstream.
    model: GPTNeoXForCausalLM = GPTNeoXForCausalLM(config)  # type: ignore[no-untyped-call]
    model.double()
    model.eval()  # type: ignore[no-untyped-call]
    with torch.no_grad():
        for weight in model.parameters():
            if weight.dim() > 1:
                weight.mul_(4)  # Predictions then depend visibly on the context.
    return model


def _is_done(row: list[int]) -> bool:
    return row[-1] < 3


def _one_at_a_time(model: GPTNeoXForCausalLM, context: list[int], seed: int) -> list[int]:
    uniforms = torch.rand(
        MAX_NEW, dtype=torch.float64, generator=torch.Generator().manual_seed(seed)
    )
    row: list[int] = []
    for uniform in uniforms:
        with torch.inference_mode():
            logits = model(input_ids=torch.tensor([context + row]), use_cache=False).logits[0, -1]
        cumulative = torch.softmax(logits, dim=-1).cumsum(dim=-1)
        row.append(int(torch.searchsorted(cumulative, uniform * cumulative[-1], right=True)))
        if _is_done(row):
            break
    return row


def test_sharing_the_context_draws_what_separate_sequences_draw() -> None:
    model = _model()
    tokens = np.random.default_rng(0).integers(0, VOCAB, size=60).astype(np.int32)
    starts = [16, 25, 31, 40, 58]
    seeds = list(range(len(starts) * SAMPLES))
    result = sample_sharing_context(
        model,
        tokens,
        starts,
        context_tokens=CONTEXT,
        n_samples=SAMPLES,
        max_new_tokens=MAX_NEW,
        seeds=seeds,
        is_done=_is_done,
        device=torch.device("cpu"),
    )
    expected = [
        [
            _one_at_a_time(model, tokens[start - CONTEXT : start].tolist(), seeds[s * SAMPLES + k])
            for k in range(SAMPLES)
        ]
        for s, start in enumerate(starts)
    ]
    assert result == expected
    # Samples left the batch at different steps, which is where the bookkeeping could go wrong.
    assert len({len(row) for rows in result for row in rows}) > 3


def test_reading_windows_draws_what_separate_sequences_draw() -> None:
    model = _model()
    tokens = np.random.default_rng(0).integers(0, VOCAB, size=75).astype(np.int32)
    window = 36
    # Windows begin at 0, 20 and 40; the last one runs past the end of the text.
    starts, begins = [16, 25, 35, 36, 58, 74], [0, 0, 0, 20, 40, 40]
    seeds = list(range(len(starts) * SAMPLES))
    result = sample_in_windows(
        model,
        tokens,
        starts,
        context_tokens=CONTEXT,
        window_tokens=window,
        n_samples=SAMPLES,
        max_new_tokens=MAX_NEW,
        seeds=seeds,
        is_done=_is_done,
        device=torch.device("cpu"),
    )
    expected = [
        [
            _one_at_a_time(model, tokens[begin:start].tolist(), seeds[s * SAMPLES + k])
            for k in range(SAMPLES)
        ]
        for s, (start, begin) in enumerate(zip(starts, begins, strict=True))
    ]
    assert result == expected


def test_a_model_with_recurrent_layers_is_refused() -> None:
    model = _model()
    model.config.layer_types = ["linear_attention", "full_attention"]
    with pytest.raises(ValueError, match="full attention"):
        sample_sharing_context(
            model,
            np.zeros(20, dtype=np.int32),
            [16],
            context_tokens=CONTEXT,
            n_samples=1,
            max_new_tokens=2,
            seeds=[0],
            is_done=_is_done,
            device=torch.device("cpu"),
        )
