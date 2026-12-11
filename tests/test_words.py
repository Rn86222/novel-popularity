import numpy as np
import pytest

from novel_popularity.words import (
    Lexicon,
    TokenTable,
    book_split,
    lexicon_share,
    near_repeat,
    rarity,
    split_words,
    word_sums,
)

TEXTS = [" the", " cat", "s", ".", " The", " dog", "!", "x"]
TABLE = TokenTable.from_texts(TEXTS)
# " the cats . the cats"
IDS = np.array([0, 1, 2, 3, 0, 1, 2], dtype=np.int64)


class TestTokenTable:
    def test_word_starts(self) -> None:
        assert TABLE.starts_word.tolist() == [True, True, False, True, True, True, True, False]

    def test_lowercase_maps_to_existing_token(self) -> None:
        assert TABLE.lower[4] == 0
        assert TABLE.lower[1] == 1


class TestSplitWords:
    def test_groups_continuation_pieces(self) -> None:
        words = split_words(IDS, TABLE)
        assert words.first.tolist() == [0, 1, 3, 4, 5]

    def test_same_word_same_key(self) -> None:
        keys = split_words(IDS, TABLE).keys
        assert keys[0] == keys[3]
        assert keys[1] == keys[4]
        assert len({int(k) for k in keys}) == 3

    def test_piece_order_matters(self) -> None:
        a = split_words(np.array([1, 2], dtype=np.int64), TABLE).keys[0]
        b = split_words(np.array([1, 7], dtype=np.int64), TABLE).keys[0]
        assert a != b

    def test_punctuation_is_not_alphabetic(self) -> None:
        assert split_words(IDS, TABLE).alpha.tolist() == [True, True, False, True, True]

    def test_fold_case(self) -> None:
        ids = np.array([0, 4], dtype=np.int64)
        assert len(set(split_words(ids, TABLE).keys.tolist())) == 2
        assert len(set(split_words(ids, TABLE, fold_case=True).keys.tolist())) == 1

    def test_empty(self) -> None:
        with pytest.raises(ValueError, match="no tokens"):
            split_words(np.array([], dtype=np.int64), TABLE)


def test_word_sums() -> None:
    words = split_words(IDS, TABLE)
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    assert word_sums(values, words).tolist() == [1.0, 5.0, 4.0, 5.0, 13.0]


class TestNearRepeat:
    def test_within_window(self) -> None:
        near = near_repeat(split_words(IDS, TABLE), window=10)
        assert near.tolist() == [False, False, False, True, True]

    def test_outside_window(self) -> None:
        # "the" recurs 4 tokens later, "cats" 4 tokens later
        near = near_repeat(split_words(IDS, TABLE), window=3)
        assert not near.any()

    def test_no_window_excludes_nothing(self) -> None:
        assert not near_repeat(split_words(IDS, TABLE), window=None).any()


class TestRarity:
    def test_leaves_the_book_out(self) -> None:
        book = split_words(IDS, TABLE).keys
        other = split_words(np.array([0, 5], dtype=np.int64), TABLE).keys
        lexicon = Lexicon.from_books([book, other])
        # corpus: the 3, cats 2, "." 1, dog 1 -> total 7, 4 types
        # this book holds 5 words; "the" appears twice here, once elsewhere
        u = rarity(book, lexicon)
        denominator = 7 - 5 + 4
        assert u[0] == pytest.approx(np.log(denominator) - np.log(1 + 1))
        assert u[1] == pytest.approx(np.log(denominator) - np.log(0 + 1))

    def test_rarer_words_score_higher(self) -> None:
        common = split_words(np.array([0] * 9, dtype=np.int64), TABLE).keys
        book = split_words(np.array([0, 5], dtype=np.int64), TABLE).keys
        u = rarity(book, Lexicon.from_books([common, book]))
        assert u[1] > u[0]


class TestBookSplit:
    def test_context_gain_is_rarity_minus_surprisal(self) -> None:
        lexicon = Lexicon.from_books([split_words(IDS, TABLE).keys])
        surprisal = np.array([np.nan, 1.0, 1.0, 0.5, 2.0, 3.0, 0.0])
        result = book_split(IDS, surprisal, TABLE, lexicon, window=None)
        words = split_words(IDS, TABLE)
        u = rarity(words.keys, lexicon)
        s = word_sums(surprisal, words)
        used = np.array([False, True, False, True, True])  # first word NaN, "." not alphabetic
        assert result["U"] == pytest.approx(u[used].mean())
        assert result["G"] == pytest.approx((u - s)[used].mean())
        assert result["share_used"] == pytest.approx(3 / 5)

    def test_window_removes_repeats(self) -> None:
        lexicon = Lexicon.from_books([split_words(IDS, TABLE).keys])
        surprisal = np.array([np.nan, 1.0, 1.0, 0.5, 2.0, 3.0, 0.0])
        result = book_split(IDS, surprisal, TABLE, lexicon, window=10)
        assert result["share_used"] == pytest.approx(1 / 5)

    def test_nothing_left(self) -> None:
        lexicon = Lexicon.from_books([split_words(IDS, TABLE).keys])
        with pytest.raises(ValueError, match="no word"):
            book_split(IDS, np.full(7, np.nan), TABLE, lexicon, window=None)


def test_lexicon_share() -> None:
    assert lexicon_share(IDS, TABLE, {"the"}) == pytest.approx(0.5)
    assert lexicon_share(IDS, TABLE, {"the", "cats"}) == pytest.approx(1.0)
