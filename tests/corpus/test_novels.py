"""Which catalogue entries count as whole, single prose novels."""

from __future__ import annotations

import pandas as pd
import pytest

from novel_popularity.corpus.novels import (
    COLLECTION,
    NOT_FICTION,
    PART,
    VERSE_OR_DRAMA,
    catalogue_exclusions,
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
        ("Strive and Thrive", "Short stories; Conduct of life -- Fiction", "Anonymous"),
        ("St. Nicholas, Vol. 13, No. 9", "Children's periodicals -- Fiction", "Various"),
    ],
)
def test_collections_are_left_out(title: str, subjects: str, author: str) -> None:
    assert COLLECTION in reasons(title, subjects, author)


def test_verse_is_left_out() -> None:
    assert VERSE_OR_DRAMA in reasons("Down-Adown-Derry", "Children's poetry; Fairies -- Fiction")


@pytest.mark.parametrize(
    "title",
    [
        "Lucretia — Volume 01",
        "Adventures of Huckleberry Finn, Chapters 11 to 15",
        "Clarissa Harlowe, Volume 2 (of 9)",
    ],
)
def test_a_part_of_a_novel_is_left_out(title: str) -> None:
    assert reasons(title, "Fiction") == PART


def test_a_complete_edition_is_whole() -> None:
    assert reasons("Lucretia — Complete", "Fiction") == ""


def test_a_missing_author_is_not_an_error() -> None:
    assert reasons("Sara Crewe", "Orphans -- Juvenile fiction", None) == ""
