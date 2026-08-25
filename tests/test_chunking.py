import pytest

from novel_popularity.surprisal.chunking import Window, iter_windows


def scored_positions(n_tokens: int, window_size: int, context_prefix: int) -> list[int]:
    positions: list[int] = []
    for w in iter_windows(n_tokens, window_size, context_prefix):
        positions.extend(range(w.score_start, w.score_end))
    return positions


@pytest.mark.parametrize(
    ("n_tokens", "window_size", "context_prefix"),
    [
        (25, 10, 3),
        (100, 16, 8),
        (7, 4, 1),
        (1000, 128, 64),
        (10, 10, 5),
        (11, 10, 5),
        (50, 8, 0),
    ],
)
def test_every_token_after_the_first_is_scored_exactly_once(
    n_tokens: int, window_size: int, context_prefix: int
) -> None:
    assert scored_positions(n_tokens, window_size, context_prefix) == list(range(1, n_tokens))


@pytest.mark.parametrize(
    ("n_tokens", "window_size", "context_prefix"), [(25, 10, 3), (400, 32, 16)]
)
def test_windows_stay_within_the_model_context(
    n_tokens: int, window_size: int, context_prefix: int
) -> None:
    for w in iter_windows(n_tokens, window_size, context_prefix):
        assert w.end - w.start <= window_size


def test_scored_tokens_get_the_requested_context_once_past_the_start() -> None:
    context_prefix = 3
    windows = list(iter_windows(25, 10, context_prefix))
    # The opening window has no earlier text to draw on, so its first scored
    # tokens are unavoidably context-starved. Every later window is not.
    for w in windows[1:]:
        assert w.context_length == context_prefix


def test_short_documents_use_a_single_window() -> None:
    windows = list(iter_windows(6, 10, 3))
    assert windows == [Window(start=0, end=6, score_start=1, score_end=6)]


@pytest.mark.parametrize("n_tokens", [0, 1])
def test_documents_too_short_to_score_yield_nothing(n_tokens: int) -> None:
    assert list(iter_windows(n_tokens, 10, 3)) == []


@pytest.mark.parametrize(
    ("window_size", "context_prefix"),
    [(1, 0), (10, 10), (10, 11), (10, -1)],
)
def test_invalid_window_geometry_is_rejected(window_size: int, context_prefix: int) -> None:
    with pytest.raises(ValueError):
        list(iter_windows(100, window_size, context_prefix))


def test_window_rejects_a_scored_range_outside_its_bounds() -> None:
    with pytest.raises(ValueError):
        Window(start=0, end=10, score_start=5, score_end=11)
