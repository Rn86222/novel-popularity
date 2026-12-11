"""The 青空文庫 access ranking, on a small synthetic catalogue."""

import logging
from pathlib import Path

import pandas as pd
import pytest
from aozora_catalogue import build, row

from novel_popularity.aozora_ranking import first_published_year, load_ranking


def catalogue(tmp_path: Path, extra: list[dict[str, object]] | None = None) -> Path:
    works = {10: (5, "　長い話。"), 11: (5, "　別の話。"), 12: (7, "　三つ目。")}
    root = build(tmp_path / "aozora", works, {10: 5000.0, 12: 1800.0}, extra=extra)
    return root / "merged_combined_2022_title.csv"


class TestFirstPublishedYear:
    def test_the_gregorian_year_is_taken(self) -> None:
        assert first_published_year("「中央公論」1920（大正9）年4月") == 1920.0

    def test_a_field_without_a_year_is_missing(self) -> None:
        assert pd.isna(first_published_year("「赤い鳥」"))

    def test_a_missing_field_is_missing(self) -> None:
        assert pd.isna(first_published_year(float("nan")))


class TestLoadRanking:
    def test_only_ranked_works_are_returned(self, tmp_path: Path) -> None:
        ranking = load_ranking(catalogue(tmp_path))
        assert sorted(ranking["text_id"]) == [10, 12]

    def test_the_columns(self, tmp_path: Path) -> None:
        assert set(load_ranking(catalogue(tmp_path)).columns) == {
            "text_id",
            "access_count",
            "author_id",
            "first_published_year",
            "released_year",
        }

    def test_the_author_is_used_even_when_a_translator_carries_the_figure(
        self, tmp_path: Path
    ) -> None:
        path = build(
            tmp_path / "aozora", {10: (5, "　長い話。")}, {}, extra=[row(10, 99, "翻訳者", 5000.0)]
        )
        ranking = load_ranking(path / "merged_combined_2022_title.csv")
        assert ranking["author_id"].tolist() == [5]

    def test_a_work_with_no_author_row_falls_back_to_the_contributor(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        path = build(tmp_path / "aozora", {}, {}, extra=[row(10, 99, "翻訳者", 5000.0)])
        with caplog.at_level(logging.WARNING):
            ranking = load_ranking(path / "merged_combined_2022_title.csv")
        assert ranking["author_id"].tolist() == [99]
        assert "no author row" in caplog.text
