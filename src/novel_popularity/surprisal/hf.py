"""Token-level surprisal ``-log P(x_t | x_<t)`` from a Hugging Face causal LM."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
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

from .chunking import Window, iter_windows
from .types import ScoredDocument, ScoringMetadata

logger = logging.getLogger(__name__)

DEFAULT_WINDOW_SIZE: Final = 4096
DEFAULT_CONTEXT_PREFIX: Final = 2048
"""Measured with Qwen3-1.7B-Base; see docs/pipeline.md."""

_CONVERSION_ENV: Final = "DISABLE_SAFETENSORS_CONVERSION"

_LOGIT_SLICE: Final = 512
"""Positions per log-softmax step, to bound memory with a large vocabulary."""


@dataclass(frozen=True)
class LoadedLM:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    revision: str
    """Commit SHA the weights were loaded from."""


def load_causal_lm(model_id: str, *, revision: str, device: str, dtype: torch.dtype) -> LoadedLM:
    """A causal LM and its tokenizer at the commit ``revision`` resolves to, in eval mode."""
    resolved = resolve_revision(model_id, revision)
    logger.info("loading %s at %s", model_id, resolved)
    tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(model_id, revision=resolved)
    with _no_safetensors_conversion():
        model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
            model_id, revision=resolved, dtype=dtype, device_map=str(torch.device(device))
        )
    # transformers leaves eval() unannotated upstream; the call itself is fine.
    model.eval()  # type: ignore[no-untyped-call]
    return LoadedLM(model=model, tokenizer=tokenizer, revision=resolved)


class HFSurprisalScorer:
    """Computes surprisal for documents of any length with one model revision and window."""

    def __init__(
        self,
        model_id: str,
        *,
        revision: str = "main",
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        window_size: int = DEFAULT_WINDOW_SIZE,
        context_prefix: int = DEFAULT_CONTEXT_PREFIX,
        batch_size: int = 1,
        preprocessing: str,
        entropy: bool = False,
    ) -> None:
        if context_prefix < 1:
            raise ValueError("context_prefix must be at least 1")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if context_prefix >= window_size:
            raise ValueError(
                f"context_prefix ({context_prefix}) must be smaller than "
                f"window_size ({window_size})"
            )

        self._device = torch.device(device)
        self._dtype = dtype
        self.window_size = window_size
        self.context_prefix = context_prefix
        self.batch_size = batch_size

        loaded = load_causal_lm(model_id, revision=revision, device=device, dtype=dtype)
        self._resolved_revision = loaded.revision
        self._tokenizer = loaded.tokenizer
        self._model = loaded.model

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
            batch_size=batch_size,
            entropy=entropy,
        )

    def tokenize(self, text: str) -> npt.NDArray[np.int32]:
        encoded = self._tokenizer(text, add_special_tokens=False)["input_ids"]
        return np.asarray(encoded, dtype=np.int32)

    def score(self, text: str, *, doc_id: str | None = None) -> ScoredDocument:
        """Compute per-token surprisal in nats for ``text``."""
        token_ids = self.tokenize(text)
        n_tokens = int(token_ids.shape[0])
        surprisal = np.full(n_tokens, np.nan, dtype=np.float32)
        entropy = np.full(n_tokens, np.nan, dtype=np.float32) if self.metadata.entropy else None

        ids = torch.from_numpy(token_ids.astype(np.int64)).to(self._device)
        windows = list(iter_windows(n_tokens, self.window_size, self.context_prefix))
        for batch in _same_length_batches(windows, self.batch_size):
            batch_ids = torch.stack([ids[w.start : w.end] for w in batch])
            with torch.inference_mode():
                logits = self._model(input_ids=batch_ids).logits
            for row, window in enumerate(batch):
                scored, spread = gather(
                    logits[row],
                    batch_ids[row],
                    lo=window.score_start - window.start,
                    hi=window.score_end - window.start,
                )
                surprisal[window.score_start : window.score_end] = scored
                if entropy is not None:
                    entropy[window.score_start : window.score_end] = spread
            del logits

        return ScoredDocument(
            token_ids=token_ids,
            surprisal=surprisal,
            metadata=self.metadata,
            doc_id=doc_id,
            entropy=entropy,
        )


def _same_length_batches(windows: list[Window], batch_size: int) -> Iterator[list[Window]]:
    """Consecutive windows of one length, at most ``batch_size`` at a time: only the last
    window of a document is shorter, so it goes alone."""
    batch: list[Window] = []
    for window in windows:
        if batch and (len(batch) == batch_size or _length(window) != _length(batch[0])):
            yield batch
            batch = []
        batch.append(window)
    if batch:
        yield batch


def _length(window: Window) -> int:
    return window.end - window.start


def gather(
    logits: torch.Tensor, window_ids: torch.Tensor, *, lo: int, hi: int
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """``-log P`` of the observed tokens at local positions ``[lo, hi)``, and the entropy of
    the distribution each was drawn against."""
    if lo < 1:
        raise ValueError(f"cannot score local position {lo}: nothing precedes it")

    surprisal = np.empty(hi - lo, dtype=np.float32)
    entropy = np.empty(hi - lo, dtype=np.float32)
    for start in range(lo, hi, _LOGIT_SLICE):
        end = min(start + _LOGIT_SLICE, hi)
        log_probs = torch.log_softmax(logits[start - 1 : end - 1].float(), dim=-1)
        targets = window_ids[start:end].unsqueeze(-1)
        picked = log_probs.gather(-1, targets).squeeze(-1)
        surprisal[start - lo : end - lo] = (-picked).cpu().numpy()
        entropy[start - lo : end - lo] = (-(log_probs.exp() * log_probs).sum(-1)).cpu().numpy()
    return surprisal, entropy


@contextmanager
def _no_safetensors_conversion() -> Iterator[None]:
    """Keep transformers from fetching unused safetensors from a Hub conversion PR."""
    previous = os.environ.get(_CONVERSION_ENV)
    os.environ[_CONVERSION_ENV] = "1"
    try:
        yield
    finally:
        if previous is None:
            del os.environ[_CONVERSION_ENV]
        else:
            os.environ[_CONVERSION_ENV] = previous


def resolve_revision(model_id: str, revision: str) -> str:
    """The commit a branch name currently points at."""
    sha = model_info(model_id, revision=revision).sha
    if sha is None:
        raise RuntimeError(f"could not resolve revision {revision!r} of {model_id}")
    return sha
