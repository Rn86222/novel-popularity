"""The record of fetched Gutenberg HTML."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import pytest

from novel_popularity.corpus import gutenberg


def put(text_id: int, body: str) -> None:
    path = gutenberg.html_path(text_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def listed() -> list[int]:
    lines = gutenberg.manifest_path().read_text(encoding="utf-8").splitlines()
    return [json.loads(line)["text_id"] for line in lines]


@pytest.fixture(autouse=True)
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NOVEL_POPULARITY_DATA_DIR", str(tmp_path))


def test_files_fetched_before_an_interruption_are_recorded_on_the_next_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    put(1, "<html>one</html>")
    put(2, "<html>two</html>")
    monkeypatch.setattr(gutenberg, "_rsync", lambda paths, destination: None)
    gutenberg.fetch_html([1, 2])
    assert listed() == [1, 2]


def test_a_file_is_recorded_once() -> None:
    put(1, "<html>one</html>")
    gutenberg._record_unlisted([1])
    gutenberg._record_unlisted([1])
    assert listed() == [1]


def test_a_book_is_profiled_again_when_its_html_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gutenberg, "Pool", SerialPool)
    story = "word " * 40
    put(1, f"<html><body><p>{story}</p></body></html>")
    gutenberg._record_unlisted([1])
    assert gutenberg.body_profiles([1])[1].n_chars == len(story.strip())
    put(1, f"<html><body><p>{story}</p><p>{story}</p></body></html>")
    gutenberg.manifest_path().unlink()
    gutenberg._record_unlisted([1])
    assert gutenberg.body_profiles([1])[1].n_chars == 2 * len(story.strip())


T = TypeVar("T")


class SerialPool:
    """Stands in for multiprocessing.Pool so the test stays in one process."""

    def __init__(self, processes: int) -> None:
        del processes

    def __enter__(self) -> SerialPool:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def map(self, function: Callable[[int], T], items: list[int], chunksize: int) -> list[T]:
        del chunksize
        return [function(item) for item in items]


def test_a_candidate_never_looked_for_stops_the_selection() -> None:
    with pytest.raises(RuntimeError, match="not been fetched"):
        gutenberg._require_fetched([7])


def test_a_candidate_the_mirror_lacks_is_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gutenberg, "_rsync", lambda paths, destination: None)
    assert gutenberg.fetch_html([7]) == [7]
    gutenberg._require_fetched([7])
