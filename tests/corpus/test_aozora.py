"""青空文庫 as a corpus, on a small synthetic archive."""

from pathlib import Path

import pytest

from novel_popularity.corpus.aozora import (
    AozoraCorpus,
    AozoraLines,
    gaiji_counts,
    is_prose,
    sentence_ends,
    sentence_spans,
    strip_markup,
)
from tests.corpus.aozora_catalogue import AUTHOR_NAME, build, make_text, row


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
        # It stands for a character of the text.
        text = make_text("　※［＃「言＋墟のつくり」、第4水準2-88-74］の字。")
        assert strip_markup(text) == "※［＃「言＋墟のつくり」、第4水準2-88-74］の字。"
        assert gaiji_counts(strip_markup(text)) == 1

    @pytest.mark.parametrize("marker", ["底本：", "翻訳の底本：", "翻訳底本：", "=====底本："])
    def test_every_spelling_of_the_colophon_cuts(self, marker: str) -> None:
        assert strip_markup(f"　本文。\n{marker}どこか\n入力：だれか") == "本文。"

    def test_the_word_in_a_sentence_does_not_cut(self) -> None:
        # 底本 is a word, so only a line that starts with it ends the text.
        assert strip_markup("　彼は底本：と書いた。\n底本：どこか") == "彼は底本：と書いた。"

    def test_a_bare_carriage_return_still_breaks_lines(self) -> None:
        # Some files use a bare carriage return.
        prose = strip_markup("　一行目。\r　二行目。\r底本：どこか")
        assert prose == "一行目。\n　二行目。"


class TestSentenceEnds:
    def test_each_sentence_ends_once(self) -> None:
        assert sentence_ends("あ。い。") == (1, 3)

    def test_a_closing_quote_after_a_full_stop_counts_once(self) -> None:
        assert sentence_ends("「あ。」い。") == (3, 5)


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

    def test_sentences_end_with_their_full_stop(self) -> None:
        prose = AozoraLines().to_prose(strip_markup(make_text()))
        assert [prose.text[s:e] for s, e in prose.sentences] == [
            "吾輩は猫である。",
            "名前はまだ無い。",
            "どこで生れたか頓と見当がつかぬ。",
        ]

    def test_a_trailing_rest_without_a_full_stop_is_a_sentence(self) -> None:
        assert sentence_spans(["あ。いう"]) == [[(0, 2), (2, 4)]]

    def test_lines_are_paragraphs_and_no_chapters_are_claimed(self) -> None:
        prose = AozoraLines().to_prose(strip_markup(make_text()))
        assert len(prose.paragraphs) == 2
        assert prose.chapters == ()


class TestIsProse:
    @pytest.mark.parametrize(
        "unit", ["Down the Rabbit-Hole", "[15]", "{iv}", "By Charles Dickens", "十三", "×"]
    )
    def test_furniture_is_dropped(self, unit: str) -> None:
        assert not is_prose(unit)

    @pytest.mark.parametrize("unit", ["“Frequently.”", "He laughed.", "はい。", "「なぜ」"])
    def test_short_prose_is_kept(self, unit: str) -> None:
        assert is_prose(unit)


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

    def test_texts_come_back_without_markup(self, tmp_path: Path) -> None:
        texts = self.corpus(tmp_path).texts([10])
        assert texts[10].startswith("長い話。")
        assert "《" not in texts[10] and "底本" not in texts[10]

    def test_the_label_follows_the_files(self, tmp_path: Path) -> None:
        corpus = self.corpus(tmp_path)
        before = corpus.label
        build(tmp_path / "aozora", {**self.works(), 13: (9, "　三つ目。" + "う" * 300)}, {})
        assert corpus.label != before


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


class TestCatalogue:
    def test_the_author_is_drawn_even_when_a_translator_carries_the_ranking(
        self, tmp_path: Path
    ) -> None:
        build(
            tmp_path / "aozora",
            {10: (5, "　長い話。" + "あ" * 300 + "。\n")},
            {},
            extra=[row(10, 99, "翻訳者", 5000.0)],
        )
        drawn = AozoraCorpus(root=tmp_path / "aozora", min_chars=100).sample(1, seed=1)
        assert drawn["author"].tolist() == [AUTHOR_NAME]
