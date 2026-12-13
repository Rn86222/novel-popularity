"""Two sets of settings must never share a run directory."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from novel_popularity.config import OUTPUT_DIR_ENV, Run, resolve_run, slugify


@pytest.fixture(autouse=True)
def outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv(OUTPUT_DIR_ENV, str(tmp_path))
    return tmp_path


def make(settings: dict[str, object], *, date: str) -> Run:
    return resolve_run("scores", settings, tuple(str(v) for v in settings.values()), date=date)


class TestSlug:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("Qwen/Qwen3-1.7B-Base", "qwen-qwen3-1.7b-base"),
            ("sentences:sat-12l-sm@d70c72a", "sentences-sat-12l-sm-d70c72a"),
            ("  spaces  ", "spaces"),
        ],
    )
    def test_a_slug_is_path_safe(self, value: str, expected: str) -> None:
        assert slugify(value) == expected


class TestResolve:
    def test_the_same_settings_resume_the_same_directory(self) -> None:
        first = make({"model": "a", "preprocessing": "paragraphs"}, date="2026-08-18").save()
        # A pass resumed the next day must not start a second directory.
        again = make({"model": "a", "preprocessing": "paragraphs"}, date="2026-08-22")
        assert again.date == "2026-08-18"
        assert again.directory == first.directory

    def test_different_settings_get_different_directories(self) -> None:
        first = make({"model": "a", "preprocessing": "paragraphs"}, date="2026-08-18").save()
        other = make({"model": "a", "preprocessing": "sentences"}, date="2026-08-22").save()
        assert other.directory != first.directory
        assert other.date == "2026-08-22"

    def test_settings_left_out_of_the_name_still_get_their_own_directory(self) -> None:
        # Two draws scored the same day under one model: the name holds only the model.
        first = resolve_run("scores", {"model": "a", "draw": "short"}, ("a",), date="2026-12-13")
        first.save()
        second = resolve_run("scores", {"model": "a", "draw": "long"}, ("a",), date="2026-12-13")
        second.save()
        assert second.directory != first.directory
        again = resolve_run("scores", {"model": "a", "draw": "long"}, ("a",), date="2026-12-14")
        assert again.directory == second.directory

    def test_the_manifest_records_every_setting(self) -> None:
        run = make({"model": "a", "window_size": 4096}, date="2026-08-22").save()
        record = json.loads(run.manifest_path.read_text())
        assert record == {
            "kind": "scores",
            "date": "2026-08-22",
            "settings": {"model": "a", "window_size": 4096},
        }
