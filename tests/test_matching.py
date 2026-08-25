import pandas as pd
import pytest

from novel_popularity.goodreads.matching import match_to_works, normalize_author, normalize_title


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("Moby Dick; Or, The Whale", "Moby-Dick: or, The Whale"),
        ("The Great Gatsby", "Great Gatsby"),
        ("Alice's Adventures in Wonderland", "Alices Adventures in Wonderland"),
        ("Frankenstein; Or, The Modern Prometheus", "Frankenstein"),
        ("War and Peace", "War & Peace"),
        ("Emma (Penguin Classics)", "Emma"),
    ],
)
def test_titles_that_denote_the_same_work_share_a_key(left: str, right: str) -> None:
    assert normalize_title(left) == normalize_title(right)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("Pride and Prejudice", "Sense and Sensibility"),
        ("The Iliad", "The Odyssey"),
    ],
)
def test_distinct_works_do_not_collide(left: str, right: str) -> None:
    assert normalize_title(left) != normalize_title(right)


@pytest.mark.parametrize(
    ("gutenberg", "goodreads"),
    [
        ("Melville, Herman", "Herman Melville"),
        ("Austen, Jane", "Jane Austen"),
        ("Forster, E. M. (Edward Morgan)", "E.M. Forster"),
        ("Dostoyevsky, Fyodor", "Fyodor Dostoyevsky"),
    ],
)
def test_author_names_normalise_across_sources(gutenberg: str, goodreads: str) -> None:
    assert normalize_author(gutenberg) == normalize_author(goodreads)


def make_works() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "work_id": ["w1", "w2", "w3"],
            "title_without_series": ["Moby-Dick: or, The Whale", "Moby Dick", "Emma"],
            "author_name": ["Herman Melville", "Herman Melville", "Jane Austen"],
            "ratings_count": [1000, 50, 700],
        }
    )


@pytest.mark.parametrize("missing", [None, float("nan"), 0])
def test_missing_values_normalise_to_empty_rather_than_raising(missing: object) -> None:
    # NaN is a truthy float, so a plain falsiness guard would let it through.
    assert normalize_author(missing) == ""
    assert normalize_title(missing) == ""


def test_matching_tolerates_rows_with_no_author() -> None:
    candidates = pd.DataFrame(
        {"title": ["Emma", "Anonymous Work"], "author": ["Austen, Jane", float("nan")]}
    )
    matched = match_to_works(candidates, make_works())
    assert list(matched["title"]) == ["Emma"]


def test_matching_prefers_the_most_read_of_duplicate_works() -> None:
    candidates = pd.DataFrame(
        {"title": ["Moby Dick; Or, The Whale"], "author": ["Melville, Herman"]}
    )
    matched = match_to_works(candidates, make_works())
    assert list(matched["work_id"]) == ["w1"]
    assert list(matched["ratings_count"]) == [1000]


def test_unmatched_candidates_are_dropped_not_guessed() -> None:
    candidates = pd.DataFrame(
        {
            "title": ["Emma", "A Book That Does Not Exist"],
            "author": ["Austen, Jane", "Nobody, A."],
        }
    )
    matched = match_to_works(candidates, make_works())
    assert list(matched["title"]) == ["Emma"]


def test_two_digitisations_of_one_work_collapse_to_a_single_row() -> None:
    # Gutenberg holds several scans of the same novel. Kept apart, each would
    # contribute the same popularity value as an independent observation.
    candidates = pd.DataFrame(
        {
            "title": ["Emma", "Emma (Illustrated)"],
            "author": ["Austen, Jane", "Austen, Jane"],
            "n_chars": [400_000, 900_000],
        }
    )
    matched = match_to_works(candidates, make_works())
    assert len(matched) == 1
    assert matched.iloc[0]["n_chars"] == 900_000, "the fuller text should survive"


def test_deduplication_works_without_a_length_column() -> None:
    candidates = pd.DataFrame({"title": ["Emma", "Emma"], "author": ["Austen, Jane"] * 2})
    assert len(match_to_works(candidates, make_works())) == 1


def test_distinct_works_are_both_kept() -> None:
    candidates = pd.DataFrame(
        {
            "title": ["Emma", "Moby Dick"],
            "author": ["Austen, Jane", "Melville, Herman"],
            "n_chars": [400_000, 1_200_000],
        }
    )
    assert len(match_to_works(candidates, make_works())) == 2


def test_the_same_title_by_a_different_author_does_not_match() -> None:
    candidates = pd.DataFrame({"title": ["Emma"], "author": ["Flaubert, Gustave"]})
    assert match_to_works(candidates, make_works()).empty


@pytest.mark.parametrize(
    ("gutenberg", "goodreads"),
    [
        # NFKD splits the accent off its letter, and the accent is not a word
        # character: without folding, both keys become "gur".
        ("Ségur, Sophie, comtesse de", "Sophie Ségur"),
        ("Ségur, Sophie, comtesse de", "Sophie Segur"),
        ("Bronte, Charlotte", "Charlotte Brontë"),
        # Only the comma-less spelling carries the suffix into the surname rule,
        # so the two sources disagree unless suffixes are dropped.
        ("Doe, John, Jr.", "John Doe Jr."),
        ("Holmes, Oliver Wendell, Jr.", "Oliver Wendell Holmes Jr"),
        ("Doe, John, III", "John Doe III"),
    ],
)
def test_accents_and_suffixes_do_not_split_the_surname(gutenberg: str, goodreads: str) -> None:
    assert normalize_author(gutenberg) == normalize_author(goodreads)


def test_a_name_that_is_only_a_suffix_keeps_it_rather_than_becoming_empty() -> None:
    # Dropping the last token unconditionally would key this row on the empty
    # string, which then collides with every other author whose name is missing.
    assert normalize_author("Jr.") == "jr"


def test_accented_titles_match_their_unaccented_spelling() -> None:
    assert normalize_title("Les Misérables") == normalize_title("Les Miserables")


def test_suffix_stripping_does_not_merge_different_authors() -> None:
    assert normalize_author("John Doe Jr.") != normalize_author("John Roe Jr.")
