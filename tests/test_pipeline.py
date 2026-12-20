"""Preprocessing and surprisal stages: caching, retention and refusal of mismatched input."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novel_popularity.config import Run
from novel_popularity.corpus import Prose
from novel_popularity.pipeline import (
    StoredProse,
    _load_or_score,
    _needs_scoring,
    prepare_prose,
    scored_books,
)
from novel_popularity.surprisal import ScoredDocument, ScoringMetadata
from tests.surprisal.scoring_metadata import make_metadata


class FakeScorer:
    def __init__(self, metadata: ScoringMetadata) -> None:
        self.metadata = metadata


def write_cache(path: Path, metadata: ScoringMetadata) -> None:
    surprisal = np.arange(4, dtype=np.float32)
    surprisal[0] = np.nan
    ScoredDocument(
        token_ids=np.arange(4, dtype=np.int32), surprisal=surprisal, metadata=metadata
    ).save(path)


def test_a_matching_cache_is_reused(tmp_path: Path) -> None:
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
        ("preprocessing", "other"),
    ],
)
def test_a_cache_from_different_settings_needs_rescoring(
    tmp_path: Path, field: str, value: object
) -> None:
    path = tmp_path / "1.npz"
    write_cache(path, make_metadata(**{field: value}))
    assert _needs_scoring(path, FakeScorer(make_metadata()), force=False)  # type: ignore[arg-type]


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
        kept = int(len(raw) * self._share)
        return Prose(raw[:kept], (), ((0, kept),) if kept else (), (), len(raw))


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
    return pd.DataFrame({"text_id": ids})


class TestPrepareProse:
    """A rule that fits nothing must fail at the preprocessing stage."""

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
        # Otherwise the next pass would skip it and report nothing.
        run = prose_run(tmp_path, monkeypatch, "nothing")
        for _ in range(2):
            with pytest.raises(ValueError):
                prepare_prose(draw([1]), Rule(0.0, "nothing"), run, source=Books([1]))
        assert not (run.directory / "1.json").exists()

    def test_a_label_the_run_does_not_hold_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = prose_run(tmp_path, monkeypatch, "whole")
        with pytest.raises(ValueError, match="but the preprocessor is"):
            prepare_prose(draw([1]), Rule(1.0, "other"), run, source=Books([1]))


def test_prose_under_another_preprocessing_is_refused(tmp_path: Path) -> None:
    prose = tmp_path / "1.json"
    StoredProse(1, "other", "text", (), (), (), 1.0, {}, {}).save(prose)
    scorer = FakeScorer(make_metadata(preprocessing="mine"))
    with pytest.raises(ValueError, match="preprocessed as 'other'"):
        _load_or_score(tmp_path / "1.npz", prose, scorer, force=False)  # type: ignore[arg-type]


def test_scored_books_lists_each_book_with_its_run_settings_and_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NOVEL_POPULARITY_OUTPUT_DIR", str(tmp_path))
    Run("prose", "2026-01-01", ("p",), {"corpus": "books-v1"}).save()
    scores = Run(
        "scores", "2026-01-01", ("s",), {"window_size": 512, "prose_run": "2026-01-01_p"}
    ).save()
    for path in (scores.directory / "surprisal/1.npz", scores.directory / "units/1.parquet"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    (scores.directory / "surprisal/2.npz").touch()

    books = scored_books()
    assert books["text_id"].tolist() == [1, 2]
    assert books["has_units"].tolist() == [True, False]
    assert set(books["corpus"]) == {"books-v1"}
    assert set(books["window_size"]) == {512}
