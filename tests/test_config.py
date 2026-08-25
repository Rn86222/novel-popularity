"""A run's directory is its identity: two sets of settings must never share one.

Before runs existed, ``outputs/surprisal/`` was a single directory, so rescoring
under new preprocessing overwrote the sequences the report was built from, file by
file, with nothing recording that they were gone.
"""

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
    def test_the_date_leads_and_the_parts_follow(self) -> None:
        run = Run("scores", "2026-08-22", ("Qwen3-1.7B-Base-ea980cb", "w4096-c2048"), {})
        assert run.slug == "2026-08-22_qwen3-1.7b-base-ea980cb_w4096-c2048"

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

    def test_the_manifest_records_every_setting(self) -> None:
        run = make({"model": "a", "window_size": 4096}, date="2026-08-22").save()
        record = json.loads(run.manifest_path.read_text())
        assert record == {
            "kind": "scores",
            "date": "2026-08-22",
            "settings": {"model": "a", "window_size": 4096},
        }

    def test_saving_twice_does_not_rewrite_the_manifest(self) -> None:
        run = make({"model": "a"}, date="2026-08-18").save()
        stamp = run.manifest_path.stat().st_mtime_ns
        run.save()
        assert run.manifest_path.stat().st_mtime_ns == stamp

    def test_an_unreadable_manifest_does_not_stop_resolution(self) -> None:
        run = make({"model": "a"}, date="2026-08-18").save()
        run.manifest_path.write_text("not json")
        # Falls through to a fresh directory rather than raising: a corrupt
        # manifest must not make the pipeline unrunnable.
        assert make({"model": "a"}, date="2026-08-22").date == "2026-08-22"
