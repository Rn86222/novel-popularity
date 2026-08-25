"""Behaviour of chapter-boundary recovery and the elevation test."""

from __future__ import annotations

import numpy as np
import pytest

from novel_popularity.chapters import (
    boundary_columns,
    elevation_at,
    is_heading,
    prose_and_boundaries,
)

BOOK = "\n\n".join(
    [
        "CHAPTER I",
        " ".join(["alpha"] * 40),
        "CHAPTER II",
        " ".join(["beta"] * 40),
        "III.",
        " ".join(["gamma"] * 40),
    ]
)


class TestHeadingDetection:
    @pytest.mark.parametrize(
        "line",
        ["CHAPTER I", "Chapter 12", "BOOK THIRD", "Part 2.", "LETTER IV", "XIV.", "7"],
    )
    def test_headings_are_recognised(self, line: str) -> None:
        assert is_heading(line)

    @pytest.mark.parametrize(
        "line",
        [
            "Part of the difficulty was that nobody agreed.",
            "Chapter and verse were quoted at him.",
            "14 men stood on the shore that morning.",
            "",
        ],
    )
    def test_prose_is_not_a_heading(self, line: str) -> None:
        assert not is_heading(line)


class TestProseAndBoundaries:
    def test_headings_are_dropped_by_default(self) -> None:
        prose, offsets = prose_and_boundaries(BOOK)
        assert "CHAPTER" not in prose
        assert len(offsets) == 3
        assert offsets[0] == 0

    def test_boundaries_land_where_the_chapters_join(self) -> None:
        """Without headings a boundary is the seam between two chapters."""
        prose, offsets = prose_and_boundaries(BOOK)
        for offset in offsets[1:]:
            assert prose[offset - 1] == "\n"

    def test_keeping_headings_puts_them_in_the_prose(self) -> None:
        prose, offsets = prose_and_boundaries(BOOK, keep_headings=True)
        assert "CHAPTER I" in prose
        assert len(offsets) == 3
        for offset in offsets:
            assert prose[offset:].lstrip().upper().startswith(("CHAPTER", "III"))

    def test_the_two_versions_share_their_boundary_count(self) -> None:
        """Only the text differs between them, never which divisions were found."""
        assert len(prose_and_boundaries(BOOK)[1]) == len(
            prose_and_boundaries(BOOK, keep_headings=True)[1]
        )


class TestBoundaryColumns:
    def test_a_boundary_halfway_through_lands_halfway_along(self) -> None:
        starts = np.arange(0, 6_400, 1.0)  # one character per token
        columns = boundary_columns(
            [0, 3_200], starts, n_tokens=6_400, n_positions=100, tokens_per_point=32
        )
        assert columns[0] == 0
        assert columns[1] == pytest.approx(50, abs=1)

    def test_boundaries_past_the_end_are_dropped(self) -> None:
        starts = np.arange(0, 1_000, 1.0)
        assert (
            boundary_columns(
                [999_999], starts, n_tokens=1_000, n_positions=100, tokens_per_point=32
            )
            == []
        )


class TestElevation:
    def test_a_spike_at_the_marked_columns_is_detected(self) -> None:
        rng = np.random.default_rng(3)
        strength = rng.normal(size=1_000)
        columns = list(range(0, 1_000, 100))
        for c in columns:
            strength[c] += 6.0
        observed, p, coverage = elevation_at(
            strength, columns, tolerance=0, n_permutations=500, rng=rng
        )
        assert observed > 1.0
        assert p < 0.01
        assert coverage == pytest.approx(0.01)

    def test_a_uniformly_loud_book_scores_zero(self) -> None:
        """The null is the book itself, so overall loudness must not register."""
        rng = np.random.default_rng(4)
        strength = 50.0 + rng.normal(size=1_000)
        # A hundred marked columns rather than ten: the mean of ten standard
        # normals has a standard error of 0.32, so a tighter bound on ten would
        # be testing the draw rather than the standardisation.
        observed, p, _ = elevation_at(
            strength, list(range(0, 1_000, 10)), tolerance=0, n_permutations=500, rng=rng
        )
        assert abs(observed) < 0.3
        assert p > 0.05

    def test_coverage_reaches_one_when_every_column_is_marked(self) -> None:
        rng = np.random.default_rng(5)
        _, _, coverage = elevation_at(
            rng.normal(size=100), list(range(100)), tolerance=2, n_permutations=10, rng=rng
        )
        assert coverage == 1.0


class TestOffsetWindow:
    """Shifting the window past the boundary separates the seam from the passage."""

    def _book(self, where: str) -> np.ndarray:
        rng = np.random.default_rng(9)
        strength = rng.normal(size=1_000)
        for c in range(0, 1_000, 100):
            if where == "at the seam":
                strength[c] += 8.0
            else:
                strength[c + 10 : c + 20] += 8.0
        return strength

    def test_a_spike_only_at_the_seam_vanishes_when_shifted(self) -> None:
        rng = np.random.default_rng(10)
        columns = list(range(0, 1_000, 100))
        book = self._book("at the seam")
        centred, _, _ = elevation_at(book, columns, tolerance=1, n_permutations=500, rng=rng)
        shifted, p, _ = elevation_at(
            book, columns, tolerance=4, n_permutations=500, rng=rng, offset=15
        )
        assert centred > 1.0
        assert shifted < 0.5
        assert p > 0.05

    def test_a_spike_in_the_passage_is_found_only_when_shifted(self) -> None:
        rng = np.random.default_rng(11)
        columns = list(range(0, 1_000, 100))
        book = self._book("in the passage")
        centred, _, _ = elevation_at(book, columns, tolerance=1, n_permutations=500, rng=rng)
        shifted, p, _ = elevation_at(
            book, columns, tolerance=4, n_permutations=500, rng=rng, offset=15
        )
        assert shifted > centred
        assert p < 0.01
