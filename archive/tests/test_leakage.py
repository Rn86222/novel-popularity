"""Behaviour of the reproduction-volume probes, without touching the network."""

from __future__ import annotations

import json
import urllib.error

from novel_popularity.leakage import (
    Payload,
    Response,
    count_occurrences,
    probe_set,
    region_counts,
)

PROSE = " ".join(f"word{i}" for i in range(200))


class TestProbeSet:
    def test_two_regions_are_taken_from_different_places(self) -> None:
        taken = probe_set(PROSE, n_words=10, n_probes=3, stride=5)
        assert set(taken) == {"opening", "middle"}
        assert taken["opening"][0].split()[0] == "word0"
        assert taken["middle"][0].split()[0] == "word100"

    def test_probes_within_a_region_overlap_and_advance(self) -> None:
        """One probe per region is silently unreliable; several are the point."""
        taken = probe_set(PROSE, n_words=10, n_probes=3, stride=4)
        firsts = [p.split()[0] for p in taken["opening"]]
        assert firsts == ["word0", "word4", "word8"]
        assert all(len(p.split()) == 10 for p in taken["opening"])

    def test_the_probe_starts_where_the_caller_says(self) -> None:
        """Starting at character zero measures title pages, which are not the book."""
        taken = probe_set(PROSE, start=PROSE.index("word30"), n_words=10, n_probes=2, stride=5)
        assert taken["opening"][0].split()[0] == "word30"

    def test_a_short_text_yields_nothing(self) -> None:
        assert probe_set("one two three four five", n_words=10, n_probes=3) == {}


class TestRegionCounts:
    def test_failed_lookups_are_dropped_not_counted_as_zero(self) -> None:
        """Zero means unreproduced, so a failure must not be recorded as one."""
        answers = iter([5, None, 7])
        assert region_counts(["a", "b", "c"], count=lambda _: next(answers)) == [5, 7]

    def test_all_failures_give_an_empty_list(self) -> None:
        assert region_counts(["a", "b"], count=lambda _: None) == []


class TestCountOccurrences:
    def test_a_count_is_returned(self) -> None:
        calls = []

        def post(payload: Payload, *, timeout: float) -> Response:
            calls.append(payload)
            return {"count": 42}

        assert count_occurrences("some text", post=post) == 42
        assert calls[0]["query"] == "some text"
        assert calls[0]["query_type"] == "count"

    def test_transport_failures_are_retried_with_growing_delays(self) -> None:
        """A batch of thousands will hit a timeout; it must not lose the run."""
        attempts = []
        waits: list[float] = []

        def post(payload: Payload, *, timeout: float) -> Response:
            attempts.append(1)
            if len(attempts) < 3:
                raise urllib.error.URLError("connection reset")
            return {"count": 7}

        assert count_occurrences("t", post=post, sleep=waits.append, base_delay=1.0) == 7
        assert len(attempts) == 3
        assert waits == [1.0, 2.0]

    def test_giving_up_returns_none_rather_than_zero(self) -> None:
        """Zero is a real answer here — an unreproduced passage — so a failure
        must never be recorded as one."""

        def post(payload: Payload, *, timeout: float) -> Response:
            raise TimeoutError("slow")

        assert count_occurrences("t", post=post, sleep=lambda _: None, max_attempts=2) is None

    def test_an_error_in_the_body_is_not_retried(self) -> None:
        attempts = []

        def post(payload: Payload, *, timeout: float) -> Response:
            attempts.append(1)
            return {"error": "[Flask] Invalid index: nope"}

        assert count_occurrences("t", index="nope", post=post) is None
        assert len(attempts) == 1

    def test_malformed_json_is_treated_as_a_transport_failure(self) -> None:
        """A truncated response is a transport problem, not a refusal, so it is
        retried rather than recorded as an answer."""
        attempts = []

        def post(payload: Payload, *, timeout: float) -> Response:
            attempts.append(1)
            raise json.JSONDecodeError("bad", "", 0)

        assert count_occurrences("t", post=post, sleep=lambda _: None, max_attempts=3) is None
        assert len(attempts) == 3
