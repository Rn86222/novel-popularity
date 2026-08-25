"""What the pipeline needs from a corpus, and nothing more.

Everything Gutenberg-specific — the packaged snapshot, the ``METADATA`` JSON,
the Library of Congress class letters that decide what counts as a novel — sits
behind this, so that a second corpus is a new implementation rather than an edit
to :mod:`novel_popularity.pipeline`.
"""

from __future__ import annotations

from typing import Protocol

import pandas as pd


class Corpus(Protocol):
    """A pinned collection of novels that can be sampled from and read."""

    @property
    def label(self) -> str:
        """Identifies the corpus and the version of it.

        Recorded on every sampled row. Two corpora disagreeing here drew from
        different books and must not be pooled.
        """

    def sample(self, n: int, *, seed: int) -> pd.DataFrame:
        """Draw ``n`` novels uniformly at random, never by a popularity ranking.

        Returns one row per book with at least ``text_id`` (unique within the
        corpus), ``title``, ``author`` and ``n_chars``. Fewer than ``n`` rows
        means the corpus holds fewer.
        """

    def texts(self, text_ids: list[int]) -> dict[int, str]:
        """Full text for the requested ids, omitting any the corpus lacks.

        Takes every id at once rather than one per call: a packaged snapshot is
        far cheaper to scan once than per book.
        """
