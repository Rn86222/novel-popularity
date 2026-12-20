"""Surprisal, entropy and UID of a sentence from token probabilities (docs/research-plan.md)."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt
import torch

from .selection import TokenRanges


@dataclass(frozen=True)
class TokenMeasures:
    s_tok: float
    h_tok: float
    u: float
    n_tokens: int


def summarise(
    surprisal: npt.NDArray[np.float64], entropy: npt.NDArray[np.float64]
) -> TokenMeasures:
    """Per-token means of surprisal and entropy, and the variance of surprisal (``U``)."""
    if len(surprisal) == 0:
        raise ValueError("a sentence needs at least one token")
    return TokenMeasures(
        s_tok=float(surprisal.mean()),
        h_tok=float(entropy.mean()),
        u=float(surprisal.var()),
        n_tokens=len(surprisal),
    )


class CausalLM(Protocol):
    """A Hugging Face causal LM: ``logits_to_keep`` selects the positions logits are made for."""

    def __call__(
        self, *, input_ids: torch.Tensor, attention_mask: torch.Tensor, logits_to_keep: torch.Tensor
    ) -> object: ...


def token_surprisal_and_entropy(
    logits: torch.Tensor, targets: torch.Tensor
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """``-log p`` of each target and the entropy of the distribution it was drawn against."""
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    surprisal = -log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    entropy = -(log_probs.exp() * log_probs).sum(-1)
    return surprisal.double().cpu().numpy(), entropy.double().cpu().numpy()


def measure_sentences(
    model: CausalLM,
    token_ids: npt.NDArray[np.int32],
    ranges: TokenRanges,
    selected: Sequence[int],
    *,
    context_tokens: int,
    batch_size: int,
    device: torch.device,
) -> list[TokenMeasures]:
    """Token measures of each selected sentence, given the ``context_tokens`` tokens before it."""
    ids = torch.from_numpy(token_ids.astype(np.int64))
    results: list[TokenMeasures] = []
    for batch in _batches(list(selected), batch_size):
        inputs = [ids[ranges[i, 0] - context_tokens : ranges[i, 1]] for i in batch]
        for i, piece in zip(batch, inputs, strict=True):
            if ranges[i, 0] < context_tokens:
                raise ValueError(f"sentence {i} has fewer than {context_tokens} tokens before it")
            if len(piece) == context_tokens:
                raise ValueError(f"sentence {i} owns no tokens")
        width = max(len(piece) for piece in inputs)
        padded = torch.zeros((len(inputs), width), dtype=torch.int64)
        mask = torch.zeros((len(inputs), width), dtype=torch.int64)
        for row, piece in enumerate(inputs):
            padded[row, : len(piece)] = piece
            mask[row, : len(piece)] = 1
        # Every row starts with its context, so the sentences' logits share one slice.
        keep = torch.arange(context_tokens - 1, width - 1, device=device)
        with torch.inference_mode():
            output = model(
                input_ids=padded.to(device), attention_mask=mask.to(device), logits_to_keep=keep
            )
        logits: torch.Tensor = output.logits  # type: ignore[attr-defined]  # HF ModelOutput
        for row, piece in enumerate(inputs):
            n_tokens = len(piece) - context_tokens
            surprisal, entropy = token_surprisal_and_entropy(
                logits[row, :n_tokens], piece[context_tokens:].to(device)
            )
            results.append(summarise(surprisal, entropy))
    return results


def _batches(items: list[int], size: int) -> Iterator[list[int]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]
