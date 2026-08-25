"""Loading a substitute implementation named on the command line.

``scripts/`` is not importable as a package, so the module is loaded from its
path. Worth the awkwardness: these three functions decide whether a substitute
dataset is accepted, and every one of their defects so far was found by reading
rather than by running.
"""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[1]


def run_pilot() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_pilot", REPO / "scripts" / "run_pilot.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Complete:
    label = "complete"

    def sample(self, n: int, *, seed: int) -> None: ...
    def texts(self, text_ids: list[int]) -> None: ...
    def attach(self, candidates: object) -> None: ...


class NoTexts:
    label = "no-texts"

    def sample(self, n: int, *, seed: int) -> None: ...


class TestLoading:
    def test_a_class_is_instantiated(self) -> None:
        loaded = run_pilot().load_corpus(f"{__name__}:Complete")
        assert isinstance(loaded, Complete)

    def test_an_instance_is_taken_as_it_is(self) -> None:
        assert run_pilot().load_corpus(f"{__name__}:INSTANCE").label == "prebuilt"

    def test_a_path_without_a_colon_is_refused(self) -> None:
        with pytest.raises(SystemExit, match="module:attribute"):
            run_pilot().load_corpus("novel_popularity.corpus")

    def test_an_unimportable_module_says_so(self) -> None:
        with pytest.raises(SystemExit, match="cannot load"):
            run_pilot().load_corpus("no_such_module:Thing")

    def test_a_missing_attribute_says_so(self) -> None:
        with pytest.raises(SystemExit, match="cannot load"):
            run_pilot().load_corpus("novel_popularity.corpus:NoSuchName")


class TestConformance:
    def test_only_the_absent_members_are_named(self) -> None:
        # It used to list every requirement, which reads as though all of them
        # were missing.
        with pytest.raises(SystemExit, match=r"no texts$"):
            run_pilot().load_corpus(f"{__name__}:NoTexts")

    def test_a_popularity_is_not_a_corpus(self) -> None:
        with pytest.raises(SystemExit, match="not a Corpus"):
            run_pilot().load_corpus("novel_popularity.popularity:Goodreads")

    def test_a_corpus_is_not_a_popularity(self) -> None:
        with pytest.raises(SystemExit, match="not a Popularity"):
            run_pilot().load_popularity("novel_popularity.corpus:GutenbergCorpus")

    def test_the_shipped_implementations_are_accepted(self) -> None:
        module = run_pilot()
        assert module.load_corpus("novel_popularity.corpus:GutenbergCorpus") is not None
        assert module.load_popularity("novel_popularity.popularity:Goodreads") is not None


INSTANCE = Complete()
INSTANCE.label = "prebuilt"
