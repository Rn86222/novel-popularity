"""Which catalogue entries count as whole, single prose novels."""

from __future__ import annotations

import pandas as pd
import pytest

from novel_popularity.corpus.novels import (
    COLLECTION,
    NO_BODY,
    NOT_FICTION,
    PART,
    SEPARATE_WORKS,
    TOO_LONG,
    TOO_SHORT,
    VERSE_OR_DRAMA,
    BodyProfile,
    body_exclusions,
    catalogue_exclusions,
    drop_duplicates,
)


def reasons(title: str, subjects: str, author: str | None = "Author, An") -> str:
    book = pd.DataFrame([{"title": title, "subjects": subjects, "author": author}])
    return str(catalogue_exclusions(book).iloc[0])


def test_a_novel_passes() -> None:
    assert reasons("The Day of the Beast", "Social change -- Fiction") == ""


def test_a_genre_heading_alone_marks_fiction() -> None:
    assert reasons("The Battle and the Breeze", "Sea stories") == ""


def test_a_book_about_fiction_is_not_fiction() -> None:
    subjects = "Authors, American -- Biography; Western stories -- Authorship"
    assert reasons("The Life of Bret Harte", subjects) == NOT_FICTION


@pytest.mark.parametrize(
    ("title", "subjects", "author"),
    [
        ("Elder Conklin and Other Stories", "Fiction", "Harris, Frank"),
        ("Tiverton Tales", "New England -- Fiction", "Brown, Alice"),
        ("Snowdrop & Other Tales", "Fairy tales -- Germany", "Grimm, Jacob"),
        ("St. Nicholas, Vol. 13, No. 9", "Children's periodicals -- Fiction", "Various"),
    ],
)
def test_collections_are_left_out(title: str, subjects: str, author: str) -> None:
    assert COLLECTION in reasons(title, subjects, author)


def test_verse_is_left_out() -> None:
    assert VERSE_OR_DRAMA in reasons("Down-Adown-Derry", "Children's poetry; Fairies -- Fiction")


def test_a_novel_in_verse_is_left_out() -> None:
    assert VERSE_OR_DRAMA in reasons("Aurora Leigh", "English poetry; Novels in verse")


@pytest.mark.parametrize(
    ("title", "subjects"),
    [
        ("Janet Hardy in Radio City", "Radio plays -- Juvenile fiction"),
        ("The Hand of Ethelberta: A Comedy in Chapters", "Courtship -- Fiction"),
    ],
)
def test_a_novel_about_plays_or_called_a_comedy_is_kept(title: str, subjects: str) -> None:
    assert reasons(title, subjects) == ""


def test_a_short_stories_subject_marks_a_collection() -> None:
    subjects = "Short stories; Burglars -- Fiction"
    assert COLLECTION in reasons("The Extraordinary Adventures of Arsene Lupin", subjects)


def test_a_fairy_tale_subject_does_not() -> None:
    subjects = "Chimney sweeps -- Juvenile fiction; Fairy tales -- England"
    assert reasons("The Water-Babies", subjects) == ""


@pytest.mark.parametrize(
    "title",
    [
        "Lucretia — Volume 01",
        "Adventures of Huckleberry Finn, Chapters 11 to 15",
        "Clarissa Harlowe, Volume 2 (of 9)",
        "Les Misérables, v. 1/5: Fantine",
    ],
)
def test_a_part_of_a_novel_is_left_out(title: str) -> None:
    assert reasons(title, "Fiction") == PART


@pytest.mark.parametrize(
    "title",
    [
        "Lucretia — Complete",
        "Griffith Gaunt; or, Jealousy Volumes 1 to 3 (of 3)",
        "Le Cocu (Novels of Paul de Kock Volume XVIII)",
    ],
)
def test_a_complete_edition_is_whole(title: str) -> None:
    assert reasons(title, "Fiction") == ""


def test_a_missing_author_is_not_an_error() -> None:
    assert reasons("Sara Crewe", "Orphans -- Juvenile fiction", None) == ""


@pytest.mark.parametrize(
    "title",
    [
        "Oliver Twist; or, The Parish Boy's Progress",
        "Through Space to Mars; Or, the Longest Journey on Record",
        "Philip Winwood; Embracing an Account of His Adventures",
    ],
)
def test_a_subtitle_after_a_semicolon_is_not_a_second_work(title: str) -> None:
    assert reasons(title, "Fiction") == ""


def profile(**overrides: object) -> BodyProfile:
    values: dict[str, object] = {
        "n_chars": 400_000,
        "n_words": 70_000,
        "failure": None,
        "restarts_under_new_title": 0,
        "bylines_in_body": 0,
    }
    values.update(overrides)
    return BodyProfile(**values)  # type: ignore[arg-type]  # the test fills every field


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, []),
        ({"restarts_under_new_title": 1}, [SEPARATE_WORKS]),
        ({"bylines_in_body": 2}, [SEPARATE_WORKS]),
        ({"bylines_in_body": 1}, []),
        ({"n_words": 10}, [TOO_SHORT]),
        ({"n_words": 200_000}, [TOO_LONG]),
        ({"failure": "no prose"}, [NO_BODY]),
    ],
)
def test_the_body_rules(overrides: dict[str, object], expected: list[str]) -> None:
    assert body_exclusions(profile(**overrides), min_words=40_000, max_words=100_000) == expected


def test_only_the_longest_edition_of_a_work_is_kept() -> None:
    novels = pd.DataFrame(
        {
            "title": ["Oliver Twist", "Oliver Twist; or, The Parish Boy's Progress. Illustrated"],
            "author": ["Dickens, Charles", "Dickens, Charles"],
            "n_chars": [800_000, 900_000],
        }
    )
    assert drop_duplicates(novels).tolist() == [True, False]
