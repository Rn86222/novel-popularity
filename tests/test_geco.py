"""The surprisal of a word has to land on the word readers looked at, and the
exclusions have to be the ones fixed in docs/GECO_LONG_CONTEXT.md before any
surprisal was computed."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from novel_popularity.geco import (
    READING_COLUMNS,
    analysis_table,
    build_text,
    first_token,
    load_subtlex,
    normalise,
    parse_reading,
    presented_words,
    reader_means,
    repetition,
    sum_by_word,
    token_words,
)


def _reading(
    rows: list[tuple[str, int, int, int, str, float, float, float, float]],
) -> pd.DataFrame:
    columns = [
        "PP_NR",
        "PART",
        "TRIAL",
        "WORD_ID_WITHIN_TRIAL",
        "WORD",
        "WORD_FIRST_FIX_PROGRESSIVE",
        "WORD_FIXATION_COUNT",
        "WORD_GAZE_DURATION",
        "WORD_TOTAL_READING_TIME",
    ]
    frame = pd.DataFrame(rows, columns=columns)
    frame["WORD_ID"] = (
        frame["PART"].astype(str)
        + "-"
        + frame["TRIAL"].astype(str)
        + "-"
        + frame["WORD_ID_WITHIN_TRIAL"].astype(str)
    )
    return frame


class TestText:
    def test_spans_recover_every_word(self) -> None:
        words = ["The", "cocoa.", "It", "was"]
        text = build_text(words, ["1-1", "1-1", "1-2", "1-2"])
        assert [text.text[s:e] for s, e in zip(text.starts, text.ends, strict=True)] == words

    def test_screens_are_separated_by_newlines(self) -> None:
        assert build_text(["a", "b", "c"], ["1-1", "1-1", "1-2"]).text == "a b\nc"

    def test_presented_words_follow_reading_order_not_row_order(self) -> None:
        nan = float("nan")
        reading = _reading(
            [
                ("pp1", 1, 2, 1, "third", 1, 1, 200, 200),
                ("pp1", 1, 1, 2, "second", 1, 1, 200, 200),
                ("pp1", 1, 1, 1, "first", 1, 1, 200, 200),
                ("pp2", 1, 1, 1, "first", nan, 0, nan, nan),
            ]
        )
        words = presented_words(reading)
        assert list(words["word"]) == ["first", "second", "third"]
        assert list(words["trial"]) == ["1-1", "1-1", "1-2"]


class TestTokenAlignment:
    def test_leading_space_and_newline_go_to_the_following_word(self) -> None:
        text = build_text(["ab", "cd", "ef"], ["t", "t", "u"])  # "ab cd\nef"
        offsets = [(0, 2), (2, 5), (5, 6), (6, 8)]  # "ab", " cd", "\n", "ef"
        assert list(token_words(offsets, text)) == [0, 1, 2, 2]

    def test_punctuation_merged_with_a_newline_stays_with_the_word_it_ends(self) -> None:
        text = build_text(["end.", "Next"], ["t", "u"])  # "end.\nNext"
        offsets = [(0, 3), (3, 5), (5, 9)]  # "end", ".\n", "Next"
        assert list(token_words(offsets, text)) == [0, 0, 1]

    def test_a_word_split_into_tokens_sums_them(self) -> None:
        values = np.array([1.0, 2.0, 0.5, 4.0])
        assert list(sum_by_word(np.array([0, 1, 1, 2]), values, 3)) == [1.0, 2.5, 4.0]

    def test_an_undefined_token_makes_its_word_undefined(self) -> None:
        summed = sum_by_word(np.array([0, 0, 1]), np.array([np.nan, 1.0, 2.0]), 3)
        assert np.isnan(summed[0])
        assert summed[1] == 2.0
        assert np.isnan(summed[2]), "a word with no token has no surprisal"

    def test_first_token_is_where_the_word_starts(self) -> None:
        assert list(first_token(np.array([0, 1, 1, 3]), 4)) == [0, 1, -1, 3]


class TestForms:
    @pytest.mark.parametrize(
        ("word", "form"),
        [
            ('"Evie!', "evie"),
            ("themselves,", "themselves"),
            (chr(0x2018) + "The", "the"),
            ("mater's", "mater's"),
        ],
    )
    def test_outer_punctuation_is_dropped_inner_kept(self, word: str, form: str) -> None:
        assert normalise(word) == form

    def test_repetition_counts_earlier_occurrences_and_distance(self) -> None:
        result = repetition(["a", "b", "a", "a"])
        assert list(result["prior_count"]) == [0, 0, 1, 2]
        assert np.isnan(result["words_since_last"][0])
        assert list(result["words_since_last"][2:]) == [2.0, 1.0]


def test_subtlex_pools_case_variants(tmp_path: Path) -> None:
    archive = tmp_path / "subtlex.zip"
    body = "Word\tFREQcount\tLg10WF\r\nPoirot\t9\t1.0\r\npoirot\t90\t1.9\r\nthe\t999\t3.0\r\n"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("SUBTLEXus74286wordstextversion.txt", body)
    frequency = load_subtlex(archive)
    assert frequency["poirot"] == pytest.approx(np.log10(100))
    assert frequency["the"] == pytest.approx(3.0)


class TestReaderMeans:
    def test_gaze_uses_first_pass_fixations_only(self) -> None:
        nan = float("nan")
        reading = _reading(
            [
                ("pp1", 1, 1, 1, "w", 1, 1, 200, 200),
                ("pp2", 1, 1, 1, "w", 0, 1, 900, 900),  # first fixated on a regression
                ("pp3", 1, 1, 1, "w", nan, 0, nan, nan),  # never fixated
            ]
        )
        means = reader_means(reading, "gaze")
        assert means.loc["1-1-1", "gaze_mean"] == 200
        assert means.loc["1-1-1", "gaze_n"] == 1

    def test_total_includes_regressions(self) -> None:
        reading = _reading(
            [("pp1", 1, 1, 1, "w", 1, 1, 200, 200), ("pp2", 1, 1, 1, "w", 0, 1, 900, 900)]
        )
        assert reader_means(reading, "total").loc["1-1-1", "total_mean"] == 550


class TestAnalysisTable:
    @staticmethod
    def _table(
        words: list[str], trials: list[str], start: list[int], n_readers: int = 5
    ) -> pd.DataFrame:
        frame = pd.DataFrame(
            {
                "word_id": [f"w{i}" for i in range(len(words))],
                "word": words,
                "trial": trials,
            }
        )
        reading = pd.DataFrame(
            {
                "WORD_ID": np.repeat(frame["word_id"].to_numpy(), n_readers),
                "WORD_FIRST_FIX_PROGRESSIVE": 1.0,
                "WORD_FIXATION_COUNT": 1.0,
                "WORD_GAZE_DURATION": 200.0,
                "WORD_TOTAL_READING_TIME": 250.0,
            }
        )
        n = len(words)
        frequency = pd.Series({normalise(w): 2.0 for w in words if normalise(w).isalpha()})
        return analysis_table(
            frame,
            np.full(n, 5.0),
            np.full(n, 4.0),
            np.array(start, dtype=np.int64),
            reading,
            frequency,
            min_readers=5,
            min_token=100,
            n_blocks=2,
        )

    def test_screen_edges_are_excluded(self) -> None:
        table = self._table(["a", "b", "c", "d"], ["t"] * 4, [100, 101, 102, 103])
        assert list(table["usable"]) == [False, True, True, False]

    def test_words_before_the_long_context_matters_are_excluded(self) -> None:
        table = self._table(["a", "b", "c", "d"], ["t"] * 4, [98, 99, 100, 101])
        assert list(table["usable"]) == [False, False, False, False]

    def test_a_word_after_an_unusable_word_is_excluded(self) -> None:
        table = self._table(["a", "b", "x-y", "c", "d", "e"], ["t"] * 6, list(range(100, 106)))
        assert list(table["usable"]) == [False, True, False, False, True, False]

    def test_too_few_readers_leaves_no_mean(self) -> None:
        table = self._table(["a", "b", "c"], ["t"] * 3, [100, 101, 102], n_readers=4)
        assert table["gaze_mean"].isna().all()

    def test_delta_is_short_minus_long(self) -> None:
        table = self._table(["a", "b", "c"], ["t"] * 3, [100, 101, 102])
        assert (table["delta"] == 1.0).all()

    def test_blocks_keep_screens_together_in_order(self) -> None:
        table = self._table(["a", "b", "c", "d"], ["s", "s", "t", "t"], [100, 101, 102, 103])
        assert list(table["block"]) == [0, 0, 1, 1]


def test_words_that_look_like_missing_values_survive_parsing(tmp_path: Path) -> None:
    path = tmp_path / "reading.xlsx"
    row = {column: "1" for column in READING_COLUMNS}
    rows = [{**row, "WORD": word, "WORD_GAZE_DURATION": "."} for word in ("null", "NA", "None")]
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame(rows).to_excel(writer, sheet_name="DATA", index=False)
    assert list(parse_reading(path)["WORD"]) == ["null", "NA", "None"]
