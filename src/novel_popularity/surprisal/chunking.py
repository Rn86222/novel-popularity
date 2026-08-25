"""Windowing scheme for scoring documents longer than the model's context.

A novel does not fit in a single forward pass, so it is scored in overlapping
windows. Every scored token is preceded by at least ``context_prefix`` tokens of
real context within its window, which is what keeps surprisal comparable across
positions: without it, tokens landing near a window boundary would be scored
with almost no context and appear artificially surprising.
"""

from collections.abc import Iterator
from dataclasses import dataclass


@dataclass(frozen=True)
class Window:
    """A slice of a token sequence to run through the model.

    ``start``/``end`` bound the tokens fed to the model. ``score_start``/``score_end``
    bound the subset whose surprisal is kept; tokens before ``score_start`` are fed
    as context only.
    """

    start: int
    end: int
    score_start: int
    score_end: int

    def __post_init__(self) -> None:
        if self.start < 0:
            raise ValueError(f"start must be non-negative, got {self.start}")
        if self.end <= self.start:
            raise ValueError(f"end ({self.end}) must exceed start ({self.start})")
        if not self.start <= self.score_start < self.score_end <= self.end:
            raise ValueError(
                f"scored range [{self.score_start}, {self.score_end}) must be a "
                f"non-empty subrange of [{self.start}, {self.end})"
            )

    @property
    def context_length(self) -> int:
        """Tokens of context preceding the first scored token."""
        return self.score_start - self.start


def iter_windows(n_tokens: int, window_size: int, context_prefix: int) -> Iterator[Window]:
    """Tile ``n_tokens`` with overlapping windows covering positions 1..n_tokens.

    Position 0 is never scored: it has no preceding context, so its surprisal is
    not defined under a causal model.

    Args:
        n_tokens: Length of the token sequence.
        window_size: Tokens per forward pass. Must not exceed the model context.
        context_prefix: Tokens at the head of each window used as context only.
            Larger values cost more compute (windows overlap more) but reduce the
            boundary artifact.
    """
    if window_size < 2:
        raise ValueError(f"window_size must be at least 2, got {window_size}")
    if not 0 <= context_prefix < window_size:
        raise ValueError(f"context_prefix must be in [0, {window_size}), got {context_prefix}")
    if n_tokens < 2:
        return

    cursor = 1
    while cursor < n_tokens:
        start = max(0, cursor - context_prefix) if cursor > 1 else 0
        end = min(start + window_size, n_tokens)
        yield Window(start=start, end=end, score_start=cursor, score_end=end)
        cursor = end
