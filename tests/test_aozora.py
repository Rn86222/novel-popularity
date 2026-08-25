"""青空文庫 as a substitute corpus and outcome, on a synthetic archive.

The real archive is 264 MB and lives outside the repository, so everything here
runs against a few files built in a temporary directory. What is checked is the
shape the pipeline requires: a reproducible draw, the columns the analysis reads,
and the join happening on the id the pipeline actually hands over.
"""

import logging
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from novel_popularity.aozora import (
    AozoraCorpus,
    AozoraLines,
    AozoraRanking,
    first_published_year,
    gaiji_counts,
    sentence_ends,
    strip_markup,
)

RULE = "-" * 55
BODY = "　吾輩《わがはい》は猫である。名前はまだ無い。\n一\n　どこで生れたか頓と見当がつかぬ。\n"


def make_text(body: str = BODY) -> str:
    notes = f"{RULE}\n【テキスト中に現れる記号について】\n{RULE}"
    return f"題名\n作者\n\n{notes}\n\n{body}\n底本：どこか\n"


def row(
    text_id: int, person: int, role: str, access: float | None, ndc: str = "NDC 913"
) -> dict[str, object]:
    return {
        "作品ID": text_id,
        "分類番号": ndc,
        "作品名": f"作品{text_id}",
        "姓": "夏目",
        "名": "漱石",
        "人物ID": person,
        "役割フラグ": role,
        "初出": "「中央公論」1920（大正9）年4月",
        "公開日": "2001-05-01",
        "アクセス数": access,
    }


def build(
    root: Path,
    works: dict[int, tuple[int, str]],
    ranked: dict[int, float],
    extra: list[dict[str, object]] | None = None,
    ndc: dict[int, str] | None = None,
) -> Path:
    """An archive and a catalogue holding ``works``: id -> (person id, body)."""
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(root / "cards(青空文庫テキストデータ).zip", "w") as bundle:
        for text_id, (person, body) in works.items():
            name = f"cards/{person:06d}/files/{text_id}_ruby_1/{text_id}_ruby_1.txt"
            bundle.writestr(name, make_text(body).encode("shift_jis"))
    rows = [
        row(text_id, person, "著者", ranked.get(text_id), (ndc or {}).get(text_id, "NDC 913"))
        for text_id, (person, _) in works.items()
    ]
    pd.DataFrame(rows + (extra or [])).to_csv(
        root / "merged_combined_2022_title.csv", index=False, encoding="utf-8-sig"
    )
    return root


class TestStripMarkup:
    def test_ruby_heading_and_colophon_are_removed(self) -> None:
        assert strip_markup(make_text("　親《おや》の顔。")) == "親の顔。"

    def test_inline_annotations_are_removed(self) -> None:
        assert strip_markup(make_text("　次の章［＃改ページ］だ。")) == "次の章だ。"

    def test_the_ruby_mark_is_removed(self) -> None:
        assert strip_markup(make_text("　｜親分《おやぶん》。")) == "親分。"

    def test_a_file_without_a_note_block_keeps_its_text(self) -> None:
        assert strip_markup("　本文だけ。\n底本：どこか") == "本文だけ。"

    def test_a_gaiji_notation_is_kept(self) -> None:
        # It stands for a character of the text, not for markup around it, so
        # removing it would leave a hole.
        text = make_text("　※［＃「言＋墟のつくり」、第4水準2-88-74］の字。")
        assert strip_markup(text) == "※［＃「言＋墟のつくり」、第4水準2-88-74］の字。"
        assert gaiji_counts(strip_markup(text)) == 1

    def test_an_annotation_around_a_gaiji_survives_with_it(self) -> None:
        # The consequence of keeping 外字: the enclosing annotation can no longer
        # be matched. 317 annotations in 137 of the 17,156 files.
        body = "　ネスト［＃「※［＃あ、1-2-3］」に傍点］の例。"
        assert "に傍点" in strip_markup(make_text(body))

    @pytest.mark.parametrize("marker", ["底本：", "翻訳の底本：", "翻訳底本："])
    def test_every_spelling_of_the_colophon_cuts(self, marker: str) -> None:
        assert strip_markup(f"　本文。\n{marker}どこか\n入力：だれか") == "本文。"

    def test_a_colophon_behind_a_rule_of_equals_cuts(self) -> None:
        assert strip_markup("　本文。\n" + "=" * 20 + "底本：どこか") == "本文。"

    def test_the_word_in_a_sentence_does_not_cut(self) -> None:
        # 底本 is a word, so only a line that starts with it ends the text.
        assert strip_markup("　彼は底本：と書いた。\n底本：どこか") == "彼は底本：と書いた。"

    def test_a_bare_carriage_return_still_breaks_lines(self) -> None:
        # Two files use one. Without this the whole book is a single paragraph.
        prose = strip_markup("　一行目。\r　二行目。\r底本：どこか")
        assert prose == "一行目。\n　二行目。"


class TestSentenceEnds:
    def test_each_sentence_ends_once(self) -> None:
        assert sentence_ends("あ。い。") == (1, 3)

    def test_a_closing_quote_after_a_full_stop_counts_once(self) -> None:
        assert sentence_ends("「あ。」い。") == (3, 5)

    def test_text_without_punctuation_has_no_ends(self) -> None:
        assert sentence_ends("あい") == ()


class TestAozoraLines:
    def test_paragraphs_come_from_line_breaks(self) -> None:
        prose = AozoraLines().to_prose(strip_markup(make_text()))
        assert prose.text.split("\n") == [
            "吾輩は猫である。名前はまだ無い。",
            "どこで生れたか頓と見当がつかぬ。",
        ]

    def test_a_chapter_numeral_is_dropped(self) -> None:
        assert "一" not in AozoraLines().to_prose(strip_markup(make_text())).text

    def test_the_indenting_space_is_gone(self) -> None:
        assert not AozoraLines().to_prose("　吾輩は猫である。").text.startswith("　")

    def test_sentence_ends_land_on_the_assembled_text(self) -> None:
        prose = AozoraLines().to_prose(strip_markup(make_text()))
        assert all(prose.text[index] in "。" for index in prose.sentence_ends)

    def test_the_label_names_the_rule(self) -> None:
        assert AozoraLines().label == "aozora-lines"
        assert AozoraLines().settings["min_unit_chars"] == AozoraLines().min_unit_chars


class TestFirstPublishedYear:
    def test_the_gregorian_year_is_taken(self) -> None:
        assert first_published_year("「中央公論」1920（大正9）年4月") == 1920.0

    def test_a_field_without_a_year_is_missing(self) -> None:
        assert pd.isna(first_published_year("「赤い鳥」"))

    def test_a_missing_field_is_missing(self) -> None:
        assert pd.isna(first_published_year(float("nan")))


class TestCorpus:
    def works(self) -> dict[int, tuple[int, str]]:
        return {
            10: (5, "　長い話。" + "あ" * 300 + "。\n"),
            11: (5, "　もう一つの長い話。" + "い" * 300 + "。\n"),
            12: (7, "　短い。\n"),
        }

    def corpus(self, tmp_path: Path) -> AozoraCorpus:
        build(tmp_path / "aozora", self.works(), {10: 5000.0})
        return AozoraCorpus(root=tmp_path / "aozora", min_chars=100)

    def test_short_works_are_not_drawn(self, tmp_path: Path) -> None:
        drawn = self.corpus(tmp_path).sample(10, seed=1)
        assert sorted(drawn["text_id"]) == [10, 11]

    def test_the_draw_repeats_under_the_same_seed(self, tmp_path: Path) -> None:
        corpus = self.corpus(tmp_path)
        first = corpus.sample(1, seed=7)["text_id"].tolist()
        assert first == corpus.sample(1, seed=7)["text_id"].tolist()

    def test_a_different_seed_can_draw_a_different_work(self, tmp_path: Path) -> None:
        corpus = self.corpus(tmp_path)
        drawn = {seed: corpus.sample(1, seed=seed)["text_id"].iloc[0] for seed in range(10)}
        assert len(set(drawn.values())) == 2

    def test_the_draw_carries_what_the_protocol_asks_for(self, tmp_path: Path) -> None:
        drawn = self.corpus(tmp_path).sample(2, seed=1)
        assert set(drawn.columns) == {"text_id", "title", "author", "n_chars"}
        assert (drawn["n_chars"] > 100).all()

    def test_asking_for_more_than_there_is_gives_what_there_is(self, tmp_path: Path) -> None:
        assert len(self.corpus(tmp_path).sample(50, seed=1)) == 2

    def test_texts_come_back_without_markup(self, tmp_path: Path) -> None:
        texts = self.corpus(tmp_path).texts([10])
        assert texts[10].startswith("長い話。")
        assert "《" not in texts[10] and "底本" not in texts[10]

    def test_an_absent_id_is_omitted_rather_than_empty(self, tmp_path: Path) -> None:
        assert self.corpus(tmp_path).texts([10, 999]).keys() == {10}

    def test_the_label_follows_the_files(self, tmp_path: Path) -> None:
        corpus = self.corpus(tmp_path)
        before = corpus.label
        build(tmp_path / "aozora", {**self.works(), 13: (9, "　三つ目。" + "う" * 300)}, {})
        assert corpus.label != before

    def test_the_label_names_the_collection(self, tmp_path: Path) -> None:
        assert self.corpus(tmp_path).label.startswith("aozora@")


class TestFictionFilter:
    """Narrative fiction only, the way the Gutenberg corpus keeps LoC class PZ."""

    def build(self, tmp_path: Path, ndc: dict[int, str]) -> Path:
        works = {text_id: (5, "　長い話。" + "あ" * 300 + "。\n") for text_id in ndc}
        build(tmp_path / "aozora", works, {}, ndc=ndc)
        return tmp_path / "aozora"

    @pytest.mark.parametrize("code", ["NDC 913", "NDC K913", "NDC 933", "NDC 983"])
    def test_novels_in_any_literature_are_drawn(self, tmp_path: Path, code: str) -> None:
        root = self.build(tmp_path, {10: code})
        drawn = AozoraCorpus(root=root, min_chars=100).sample(5, seed=1)
        assert drawn["text_id"].tolist() == [10]

    @pytest.mark.parametrize("code", ["NDC 911", "NDC 912", "NDC 914", "NDC 019", ""])
    def test_other_forms_are_not(self, tmp_path: Path, code: str) -> None:
        root = self.build(tmp_path, {10: code})
        assert AozoraCorpus(root=root, min_chars=100).sample(5, seed=1).empty

    def test_a_work_with_several_codes_is_drawn_on_any_of_them(self, tmp_path: Path) -> None:
        root = self.build(tmp_path, {10: "NDC 019 913"})
        assert len(AozoraCorpus(root=root, min_chars=100).sample(5, seed=1)) == 1

    def test_the_filter_can_be_turned_off(self, tmp_path: Path) -> None:
        root = self.build(tmp_path, {10: "NDC 911"})
        corpus = AozoraCorpus(root=root, min_chars=100, fiction_only=False)
        assert len(corpus.sample(5, seed=1)) == 1


class TestRanking:
    def ranking(self, tmp_path: Path) -> AozoraRanking:
        build(
            tmp_path / "aozora",
            {10: (5, "　長い話。"), 11: (5, "　別の話。"), 12: (7, "　三つ目。")},
            {10: 5000.0, 12: 1800.0},
        )
        return AozoraRanking(root=tmp_path / "aozora")

    def candidates(self) -> pd.DataFrame:
        return pd.DataFrame({"gutenberg_id": [10, 11, 12], "title": ["a", "b", "c"]})

    def test_only_ranked_works_survive(self, tmp_path: Path) -> None:
        matched = self.ranking(tmp_path).attach(self.candidates())
        assert sorted(matched["gutenberg_id"]) == [10, 12]

    def test_the_columns_the_analysis_reads_are_there(self, tmp_path: Path) -> None:
        matched = self.ranking(tmp_path).attach(self.candidates())
        for column in (
            "ratings_count",
            "log_ratings_count",
            "author_id",
            "original_publication_year",
            "collection_year",
        ):
            assert column in matched.columns

    def test_the_original_columns_survive_the_join(self, tmp_path: Path) -> None:
        assert "title" in self.ranking(tmp_path).attach(self.candidates()).columns

    def test_rows_are_never_added(self, tmp_path: Path) -> None:
        candidates = self.candidates()
        assert len(self.ranking(tmp_path).attach(candidates)) <= len(candidates)

    def test_the_id_the_pipeline_renames_to_is_what_is_joined(self, tmp_path: Path) -> None:
        # build_corpus renames text_id to gutenberg_id before calling attach, so a
        # join on text_id would match nothing.
        matched = self.ranking(tmp_path).attach(self.candidates())
        assert "text_id" not in matched.columns
        assert len(matched) == 2

    def test_a_draw_that_still_calls_it_text_id_also_joins(self, tmp_path: Path) -> None:
        candidates = self.candidates().rename(columns={"gutenberg_id": "text_id"})
        assert len(self.ranking(tmp_path).attach(candidates)) == 2

    def test_candidates_with_no_id_column_raise(self, tmp_path: Path) -> None:
        with pytest.raises(KeyError, match="gutenberg_id"):
            self.ranking(tmp_path).attach(pd.DataFrame({"title": ["a"]}))

    def test_the_label_names_the_year(self, tmp_path: Path) -> None:
        assert self.ranking(tmp_path).label.startswith("aozora-ranking-2022@")

    def test_author_id_is_the_author_even_when_the_translator_carries_the_ranking(
        self, tmp_path: Path
    ) -> None:
        build(
            tmp_path / "aozora",
            {10: (5, "　長い話。")},
            {},
            extra=[row(10, 99, "翻訳者", 5000.0)],
        )
        matched = AozoraRanking(root=tmp_path / "aozora").attach(
            pd.DataFrame({"gutenberg_id": [10]})
        )
        assert matched["author_id"].tolist() == [5]

    def test_a_work_with_no_author_row_falls_back_to_the_contributor(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        build(tmp_path / "aozora", {}, {}, extra=[row(10, 99, "翻訳者", 5000.0)])
        with caplog.at_level(logging.WARNING):
            matched = AozoraRanking(root=tmp_path / "aozora").attach(
                pd.DataFrame({"gutenberg_id": [10]})
            )
        assert matched["author_id"].tolist() == [99]
        assert "no row with role" in caplog.text
