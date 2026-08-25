"""Token-level surprisal from a Hugging Face causal LM.

Surprisal is computed teacher-forced: one forward pass over existing text yields
``-log P(x_t | x_<t)`` for every token in the window at once. This is why a
generation API (Ollama and friends) cannot be used here — those return
probabilities for tokens the model *produced*, not for tokens it was *given*.
"""

from __future__ import annotations

import logging
from typing import Final

import numpy as np
import numpy.typing as npt
import torch
import transformers
from huggingface_hub import model_info
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from .chunking import iter_windows
from .types import ScoredDocument, ScoringMetadata

logger = logging.getLogger(__name__)

DEFAULT_WINDOW_SIZE: Final = 4096
DEFAULT_CONTEXT_PREFIX: Final = 2048
"""Half the window spent on context, following the standard strided sliding-window
recipe. A stated approximation, not a solved problem: the smaller the stride the
closer the result comes to the true autoregressive decomposition, without limit,
so this value was fixed by measuring the residual drift rather than derived."""

_LOGIT_SLICE: Final = 512
"""Positions per log-softmax step.

The vocabulary is large enough (~150k for Qwen3) that materialising float32 log
probabilities for a whole window at once costs several GB. Slicing keeps peak
memory flat in the window size.
"""


class HFSurprisalScorer:
    """Scores documents of arbitrary length with a fixed windowing scheme.

    The instance is tied to one model *revision* and one windowing scheme; both
    are recorded on every document it produces so that incomparable sequences
    cannot be pooled by accident.
    """

    def __init__(
        self,
        model_id: str,
        *,
        revision: str = "main",
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        window_size: int = DEFAULT_WINDOW_SIZE,
        context_prefix: int = DEFAULT_CONTEXT_PREFIX,
        preprocessing: str = "paragraphs",
    ) -> None:
        if context_prefix < 1:
            raise ValueError(
                "context_prefix must be at least 1; scoring a token with zero "
                "context is the boundary artifact this windowing exists to avoid"
            )
        if context_prefix >= window_size:
            raise ValueError(
                f"context_prefix ({context_prefix}) must be smaller than "
                f"window_size ({window_size})"
            )

        self._resolved_revision = _resolve_revision(model_id, revision)
        self._device = torch.device(device)
        self._dtype = dtype
        self.window_size = window_size
        self.context_prefix = context_prefix

        logger.info("loading %s at %s", model_id, self._resolved_revision)
        self._tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
            model_id, revision=self._resolved_revision
        )
        self._model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=self._resolved_revision,
            dtype=dtype,
            device_map=str(self._device),
        )
        # transformers leaves eval() unannotated upstream; the call itself is fine.
        self._model.eval()  # type: ignore[no-untyped-call]

        max_positions = int(self._model.config.max_position_embeddings)
        if window_size > max_positions:
            raise ValueError(
                f"window_size ({window_size}) exceeds the model context "
                f"({max_positions}) for {model_id}"
            )

        self.metadata = ScoringMetadata(
            model_id=model_id,
            revision=self._resolved_revision,
            tokenizer_id=model_id,
            dtype=str(dtype).removeprefix("torch."),
            device=str(self._device),
            max_position_embeddings=max_positions,
            window_size=window_size,
            context_prefix=context_prefix,
            transformers_version=transformers.__version__,
            torch_version=torch.__version__,
            preprocessing=preprocessing,
        )

    def tokenize(self, text: str) -> npt.NDArray[np.int32]:
        encoded = self._tokenizer(text, add_special_tokens=False)["input_ids"]
        return np.asarray(encoded, dtype=np.int32)

    def score(self, text: str, *, doc_id: str | None = None) -> ScoredDocument:
        """Compute per-token surprisal in nats for ``text``."""
        token_ids = self.tokenize(text)
        n_tokens = int(token_ids.shape[0])
        surprisal = np.full(n_tokens, np.nan, dtype=np.float32)

        ids = torch.from_numpy(token_ids.astype(np.int64)).to(self._device)
        for window in iter_windows(n_tokens, self.window_size, self.context_prefix):
            window_ids = ids[window.start : window.end]
            with torch.inference_mode():
                logits = self._model(input_ids=window_ids.unsqueeze(0)).logits[0]
            surprisal[window.score_start : window.score_end] = _gather_surprisal(
                logits,
                window_ids,
                lo=window.score_start - window.start,
                hi=window.score_end - window.start,
            )
            del logits

        return ScoredDocument(
            token_ids=token_ids,
            surprisal=surprisal,
            metadata=self.metadata,
            doc_id=doc_id,
        )


def _gather_surprisal(
    logits: torch.Tensor, window_ids: torch.Tensor, *, lo: int, hi: int
) -> npt.NDArray[np.float32]:
    """Pick out ``-log P`` of the observed tokens at local positions ``[lo, hi)``.

    ``logits[i]`` is the distribution over the token at position ``i + 1``, so the
    prediction for position ``j`` is read from row ``j - 1``.
    """
    if lo < 1:
        raise ValueError(f"cannot score local position {lo}: nothing precedes it")

    out = np.empty(hi - lo, dtype=np.float32)
    for start in range(lo, hi, _LOGIT_SLICE):
        end = min(start + _LOGIT_SLICE, hi)
        log_probs = torch.log_softmax(logits[start - 1 : end - 1].float(), dim=-1)
        targets = window_ids[start:end].unsqueeze(-1)
        picked = log_probs.gather(-1, targets).squeeze(-1)
        out[start - lo : end - lo] = (-picked).cpu().numpy()
    return out


def _resolve_revision(model_id: str, revision: str) -> str:
    """Pin a branch name to the commit it currently points at.

    Recording ``main`` in output metadata would make results irreproducible the
    moment the repository is updated.
    """
    sha = model_info(model_id, revision=revision).sha
    if sha is None:
        raise RuntimeError(f"could not resolve revision {revision!r} of {model_id}")
    return sha
