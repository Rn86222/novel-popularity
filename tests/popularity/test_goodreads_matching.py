import pandas as pd
import pytest

from novel_popularity.popularity.goodreads.matching import (
    MATCHED,
    NO_WORK,
    SAME_WORK,
    catalogue_given_names,
    goodreads_given_names,
    match_to_works,
    normalize_author,
    normalize_title,
    same_given_names,
)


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


def test_matching_prefers_the_most_read_of_duplicate_works() -> None:
    candidates = pd.DataFrame(
        {"title": ["Moby Dick; Or, The Whale"], "author": ["Melville, Herman"]}
    )
    matched = match_to_works(candidates, make_works())
    assert list(matched["work_id"]) == ["w1"]
    assert list(matched["n_works_with_key"]) == [2]


def test_unmatched_candidates_are_kept_without_a_work() -> None:
    candidates = pd.DataFrame(
        {
            "title": ["Emma", "A Book That Does Not Exist"],
            "author": ["Austen, Jane", "Nobody, A."],
        }
    )
    matched = match_to_works(candidates, make_works())
    assert list(matched["match"]) == [MATCHED, NO_WORK]
    assert matched["work_id"].isna().tolist() == [False, True]


def test_of_two_books_on_one_work_only_the_longer_is_matched() -> None:
    candidates = pd.DataFrame(
        {
            "title": ["Emma", "Emma (Illustrated)"],
            "author": ["Austen, Jane", "Austen, Jane"],
            "n_chars": [400_000, 900_000],
        }
    )
    matched = match_to_works(candidates, make_works())
    assert list(matched["match"]) == [SAME_WORK, MATCHED]


def test_the_same_title_by_a_different_author_does_not_match() -> None:
    candidates = pd.DataFrame({"title": ["Emma"], "author": ["Flaubert, Gustave"]})
    assert list(match_to_works(candidates, make_works())["match"]) == [NO_WORK]


@pytest.mark.parametrize(
    ("gutenberg", "goodreads"),
    [
        # Without folding, the accent becomes a space and the key "gur".
        ("Ségur, Sophie, comtesse de", "Sophie Ségur"),
        ("Ségur, Sophie, comtesse de", "Sophie Segur"),
        ("Bronte, Charlotte", "Charlotte Brontë"),
        ("Doe, John, Jr.", "John Doe Jr."),
        ("Holmes, Oliver Wendell, Jr.", "Oliver Wendell Holmes Jr"),
        ("Doe, John, III", "John Doe III"),
    ],
)
def test_accents_and_suffixes_do_not_split_the_surname(gutenberg: str, goodreads: str) -> None:
    assert normalize_author(gutenberg) == normalize_author(goodreads)


def test_accented_titles_match_their_unaccented_spelling() -> None:
    assert normalize_title("Les Misérables") == normalize_title("Les Miserables")


def test_suffix_stripping_does_not_merge_different_authors() -> None:
    assert normalize_author("John Doe Jr.") != normalize_author("John Roe Jr.")


@pytest.mark.parametrize(
    ("gutenberg", "goodreads", "same"),
    [
        ("Gorky, Maksim, 1868-1936", "Maxim Gorky", True),
        ("Wood, Henry, Mrs., 1814-1887", "Mrs. Henry Wood", True),
        ("Ward, Humphry, Mrs., 1851-1920", "Mary Augusta Ward", True),
        ("Forster, E. M. (Edward Morgan)", "E.M. Forster", True),
        ("Phillips, Rog, 1909-1965", "Clyde Phillips", False),
        ("Patterson, Joseph Medill, 1879-1946", "Molly Patterson", False),
    ],
)
def test_given_names_tell_people_with_one_surname_apart(
    gutenberg: str, goodreads: str, same: bool
) -> None:
    assert (
        same_given_names(catalogue_given_names(gutenberg), goodreads_given_names(goodreads)) is same
    )


def test_a_co_author_and_not_a_volume_is_matched() -> None:
    works = pd.DataFrame(
        {
            "work_id": ["w1", "w2"],
            "title_without_series": ["Doctor Thorne: Volume III", "Set in Silver"],
            "author_name": ["Anthony Trollope", "C.N. Williamson"],
            "author_names": [["Anthony Trollope"], ["C.N. Williamson", "A.M. Williamson"]],
            "ratings_count": [16, 22],
        }
    )
    candidates = pd.DataFrame(
        {
            "title": ["Doctor Thorne", "Set in Silver"],
            "author": ["Trollope, Anthony", "Williamson, A. M. (Alice Muriel)"],
        }
    )
    assert list(match_to_works(candidates, works)["work_id"].fillna("")) == ["", "w2"]
