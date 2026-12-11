"""Overlapping windows giving every scored token at least ``context_prefix`` tokens of context."""

from collections.abc import Iterator
from dataclasses import dataclass


@dataclass(frozen=True)
class Window:
    """Tokens ``[start, end)`` go through the model; ``[score_start, score_end)`` are kept."""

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
    """Windows whose scored ranges tile positions 1..n_tokens; position 0 has no context."""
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
