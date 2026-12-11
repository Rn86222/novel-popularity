"""What the pipeline needs from a corpus."""

from __future__ import annotations

from typing import Protocol

import pandas as pd


class Corpus(Protocol):
    """A pinned collection of novels that can be sampled from and read."""

    @property
    def label(self) -> str:
        """Identifies the corpus and its version."""

    def sample(self, n: int, *, seed: int) -> pd.DataFrame:
        """Draw ``n`` novels uniformly; columns ``text_id``, ``title``, ``author``, ``n_chars``."""

    def texts(self, text_ids: list[int]) -> dict[int, str]:
        """Full text for the requested ids, omitting any the corpus lacks."""
