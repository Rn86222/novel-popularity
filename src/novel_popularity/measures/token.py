"""Surprisal, entropy and UID of a sentence from token probabilities (docs/research-plan.md)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch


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


def token_surprisal_and_entropy(
    logits: torch.Tensor, targets: torch.Tensor
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """``-log p`` of each target and the entropy of the distribution it was drawn against."""
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    surprisal = -log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    entropy = -(log_probs.exp() * log_probs).sum(-1)
    return surprisal.double().cpu().numpy(), entropy.double().cpu().numpy()
