"""The cache decision must be made the same way in both places that make it.

``score_corpus`` decides which books to load text for; ``_load_or_score`` decides
which books to score. When those two disagreed, books holding a cache file from
an earlier setting were scored without text — and silently dropped from the run
with only a warning.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novel_popularity.config import Run, ensure_dir
from novel_popularity.corpus import Prose
from novel_popularity.pipeline import (
    _needs_scoring,
    prepare_prose,
    score_corpus,
    surprisal_dir,
)
from novel_popularity.surprisal import ScoredDocument, ScoringMetadata


def make_metadata(**overrides: object) -> ScoringMetadata:
    defaults: dict[str, object] = {
        "model_id": "Qwen/Qwen3-1.7B-Base",
        "revision": "a" * 40,
        "tokenizer_id": "Qwen/Qwen3-1.7B-Base",
        "dtype": "bfloat16",
        "device": "cuda",
        "max_position_embeddings": 32768,
        "window_size": 4096,
        "context_prefix": 2048,
        "transformers_version": "5.15.0",
        "torch_version": "2.13.0+cu126",
    }
    return ScoringMetadata(**{**defaults, **overrides})  # type: ignore[arg-type]


class FakeScorer:
    def __init__(self, metadata: ScoringMetadata) -> None:
        self.metadata = metadata


def write_cache(path: Path, metadata: ScoringMetadata) -> None:
    surprisal = np.arange(4, dtype=np.float32)
    surprisal[0] = np.nan
    ScoredDocument(
        token_ids=np.arange(4, dtype=np.int32), surprisal=surprisal, metadata=metadata
    ).save(path)


def test_a_missing_cache_needs_scoring(tmp_path: Path) -> None:
    scorer = FakeScorer(make_metadata())
    assert _needs_scoring(tmp_path / "absent.npz", scorer, force=False)  # type: ignore[arg-type]


def test_a_matching_cache_does_not(tmp_path: Path) -> None:
    metadata = make_metadata()
    path = tmp_path / "1.npz"
    write_cache(path, metadata)
    assert not _needs_scoring(path, FakeScorer(metadata), force=False)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("context_prefix", 1024),
        ("window_size", 8192),
        ("model_id", "allenai/Olmo-3-1025-7B"),
        ("revision", "b" * 40),
        ("dtype", "float16"),
    ],
)
def test_a_cache_from_different_settings_needs_rescoring(
    tmp_path: Path, field: str, value: object
) -> None:
    path = tmp_path / "1.npz"
    write_cache(path, make_metadata(**{field: value}))
    assert _needs_scoring(path, FakeScorer(make_metadata()), force=False)  # type: ignore[arg-type]


def test_force_ignores_a_matching_cache(tmp_path: Path) -> None:
    metadata = make_metadata()
    path = tmp_path / "1.npz"
    write_cache(path, metadata)
    assert _needs_scoring(path, FakeScorer(metadata), force=True)  # type: ignore[arg-type]


def test_a_corrupt_cache_is_rescored_rather_than_trusted(tmp_path: Path) -> None:
    path = tmp_path / "1.npz"
    path.write_bytes(b"not an npz file")
    assert _needs_scoring(path, FakeScorer(make_metadata()), force=False)  # type: ignore[arg-type]


class Rule:
    """A preprocessing rule that keeps a fixed share of every text."""

    def __init__(self, share: float, label: str = "rule") -> None:
        self._share = share
        self._label = label

    @property
    def label(self) -> str:
        return self._label

    @property
    def settings(self) -> dict[str, object]:
        return {"share": self._share}

    def to_prose(self, raw: str) -> Prose:
        return Prose(raw[: int(len(raw) * self._share)], ())


class Books:
    """A corpus that holds the same text for every id it is asked for."""

    label = "books"

    def __init__(self, ids: list[int]) -> None:
        self._ids = ids

    def sample(self, n: int, *, seed: int) -> pd.DataFrame:
        return pd.DataFrame({"text_id": self._ids[:n]})

    def texts(self, text_ids: list[int]) -> dict[int, str]:
        return {text_id: "a" * 100 for text_id in text_ids if text_id in self._ids}


def prose_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, label: str) -> Run:
    monkeypatch.setenv("NOVEL_POPULARITY_OUTPUT_DIR", str(tmp_path))
    return Run("prose", "2026-01-01", (label,), {"preprocessing": label})


def draw(ids: list[int]) -> pd.DataFrame:
    return pd.DataFrame({"gutenberg_id": ids})


class TestPrepareProse:
    """A rule that fits nothing has to say so at the stage that produced it.

    The retention threshold is enforced book by book at scoring time, so a rule
    that empties every text used to leave this stage reporting success and the
    next one dropping the whole corpus with no reason given for it.
    """

    def test_a_rule_that_keeps_everything_writes_every_book(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = prose_run(tmp_path, monkeypatch, "whole")
        written = prepare_prose(draw([1, 2]), Rule(1.0, "whole"), run, source=Books([1, 2]))
        assert written == 2
        assert {path.name for path in run.directory.glob("*.json")} == {
            "1.json",
            "2.json",
            "manifest.json",
        }

    def test_a_rule_that_keeps_nothing_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = prose_run(tmp_path, monkeypatch, "nothing")
        with pytest.raises(ValueError, match="MIN_UNIT_CHARS"):
            prepare_prose(draw([1, 2]), Rule(0.0, "nothing"), run, source=Books([1, 2]))

    def test_a_book_reduced_to_nothing_is_not_written(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Writing it would make the next pass a no-op, and the failure would then
        # be reported once and never again.
        run = prose_run(tmp_path, monkeypatch, "nothing")
        for _ in range(2):
            with pytest.raises(ValueError):
                prepare_prose(draw([1]), Rule(0.0, "nothing"), run, source=Books([1]))
        assert not (run.directory / "1.json").exists()

    def test_books_below_the_retention_threshold_are_written_and_warned_about(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        run = prose_run(tmp_path, monkeypatch, "third")
        with caplog.at_level(logging.WARNING):
            written = prepare_prose(draw([1, 2]), Rule(1 / 3, "third"), run, source=Books([1, 2]))
        assert written == 2
        assert "2 of 2 books keep less than 50%" in caplog.text

    def test_a_rule_the_corpus_fits_warns_about_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        run = prose_run(tmp_path, monkeypatch, "most")
        with caplog.at_level(logging.WARNING):
            prepare_prose(draw([1, 2]), Rule(0.9, "most"), run, source=Books([1, 2]))
        assert caplog.text == ""

    def test_a_label_the_run_does_not_hold_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = prose_run(tmp_path, monkeypatch, "whole")
        with pytest.raises(ValueError, match="but the preprocessor is"):
            prepare_prose(draw([1]), Rule(1.0, "other"), run, source=Books([1]))


class TestScoreCorpus:
    def runs(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Run, Run]:
        monkeypatch.setenv("NOVEL_POPULARITY_OUTPUT_DIR", str(tmp_path))
        run = Run("scores", "2026-01-01", ("run",), {"model_id": "m"})
        prose = Run("prose", "2026-01-01", ("prose",), {"preprocessing": "p"})
        ensure_dir(surprisal_dir(run.save()))
        ensure_dir(prose.save().directory)
        return run, prose

    def test_a_matching_cache_is_counted_without_rescoring(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run, prose = self.runs(tmp_path, monkeypatch)
        metadata = make_metadata()
        write_cache(surprisal_dir(run) / "1.npz", metadata)
        # FakeScorer has no score(): reaching it would raise.
        assert score_corpus(draw([1]), FakeScorer(metadata), run, prose) == 1  # type: ignore[arg-type]

    def test_a_book_with_no_prose_is_skipped(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run, prose = self.runs(tmp_path, monkeypatch)
        assert score_corpus(draw([1]), FakeScorer(make_metadata()), run, prose) == 0  # type: ignore[arg-type]
