"""Data structures carrying surprisal sequences and the settings that produced them."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class ScoringMetadata:
    """Everything needed to reproduce a surprisal sequence, and to refuse to mix
    sequences that are not comparable.

    Surprisal values depend on the model, the quantisation, and the windowing
    scheme, so aggregating across differing settings is a silent correctness bug.
    """

    model_id: str
    revision: str
    """Resolved commit SHA, not a branch name: branches move."""
    tokenizer_id: str
    dtype: str
    device: str
    max_position_embeddings: int
    window_size: int
    context_prefix: int
    transformers_version: str
    torch_version: str
    preprocessing: str = "none"
    """How the text was reduced to prose before scoring. Part of the
    comparability key: the same model and window over differently preprocessed
    text produces different values at every token, so the two must never pool."""

    def comparability_key(self) -> tuple[str, ...]:
        """Fields that must agree before two sequences may be pooled."""
        return (
            self.model_id,
            self.revision,
            self.tokenizer_id,
            self.dtype,
            str(self.window_size),
            str(self.context_prefix),
            self.preprocessing,
        )


@dataclass(frozen=True)
class ScoredDocument:
    """Token-level surprisal for one document.

    ``surprisal`` is in **nats** and aligned element-wise with ``token_ids``.
    Position 0 holds NaN: the first token has no preceding context, so its
    surprisal is undefined under a causal model. Keeping the slot preserves
    alignment with the token sequence.
    """

    token_ids: npt.NDArray[np.int32]
    surprisal: npt.NDArray[np.float32]
    metadata: ScoringMetadata
    doc_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.token_ids.shape != self.surprisal.shape:
            raise ValueError(
                f"token_ids {self.token_ids.shape} and surprisal "
                f"{self.surprisal.shape} must have the same shape"
            )
        if self.token_ids.ndim != 1:
            raise ValueError(f"expected 1-D sequences, got {self.token_ids.ndim}-D")
        if len(self.surprisal) and not np.isnan(self.surprisal[0]):
            raise ValueError("position 0 must be NaN: it has no preceding context")

    @property
    def n_tokens(self) -> int:
        return int(self.token_ids.shape[0])

    @property
    def scored(self) -> npt.NDArray[np.float32]:
        """The surprisal values that are actually defined, in document order."""
        return self.surprisal[1:]

    def save(self, path: Path) -> None:
        """Persist as a single ``.npz``, metadata included.

        The metadata travels with the array by construction, so an analysis
        cannot silently read a sequence without knowing how it was produced.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            token_ids=self.token_ids,
            surprisal=self.surprisal,
            metadata=json.dumps(asdict(self.metadata)),
            doc_id=self.doc_id or "",
            extra=json.dumps(self.extra),
        )

    @classmethod
    def load(cls, path: Path) -> ScoredDocument:
        with np.load(path, allow_pickle=False) as f:
            doc_id = str(f["doc_id"])
            return cls(
                token_ids=f["token_ids"],
                surprisal=f["surprisal"],
                metadata=ScoringMetadata(**json.loads(str(f["metadata"]))),
                doc_id=doc_id or None,
                extra=json.loads(str(f["extra"])),
            )
