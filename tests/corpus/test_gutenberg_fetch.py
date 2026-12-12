"""The record of fetched Gutenberg HTML."""

from __future__ import annotations

import json
from pathlib import Path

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
