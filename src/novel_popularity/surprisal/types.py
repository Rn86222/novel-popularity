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
    """Everything needed to reproduce a surprisal sequence."""

    model_id: str
    revision: str
    """Commit SHA, not a branch name."""
    tokenizer_id: str
    dtype: str
    device: str
    max_position_embeddings: int
    window_size: int
    context_prefix: int
    transformers_version: str
    torch_version: str
    preprocessing: str = "none"
    """Label of the preprocessing the text went through."""
    batch_size: int = 1
    """Windows per forward pass; changes values only by floating-point summation order."""
    entropy: bool = False
    """Whether the entropy of each predicted distribution was stored with the surprisal."""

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
            str(self.entropy),
        )


@dataclass(frozen=True)
class ScoredDocument:
    """Surprisal in nats, aligned with ``token_ids``; position 0 is NaN. ``entropy``, when
    stored, is the entropy in nats of the distribution each token was drawn against."""

    token_ids: npt.NDArray[np.int32]
    surprisal: npt.NDArray[np.float32]
    metadata: ScoringMetadata
    doc_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    entropy: npt.NDArray[np.float32] | None = None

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
        if self.entropy is not None and self.entropy.shape != self.surprisal.shape:
            raise ValueError("entropy must align with surprisal")

    @property
    def n_tokens(self) -> int:
        return int(self.token_ids.shape[0])

    @property
    def scored(self) -> npt.NDArray[np.float32]:
        """The surprisal values that are actually defined, in document order."""
        return self.surprisal[1:]

    def save(self, path: Path) -> None:
        """Save as one ``.npz`` with the metadata."""
        path.parent.mkdir(parents=True, exist_ok=True)
        fields: dict[str, Any] = {
            "token_ids": self.token_ids,
            "surprisal": self.surprisal,
            "metadata": json.dumps(asdict(self.metadata)),
            "doc_id": self.doc_id or "",
            "extra": json.dumps(self.extra),
        }
        if self.entropy is not None:
            fields["entropy"] = self.entropy
        np.savez_compressed(path, **fields)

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
                entropy=f["entropy"] if "entropy" in f.files else None,
            )
