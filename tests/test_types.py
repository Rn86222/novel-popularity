from pathlib import Path

import numpy as np
import pytest

from novel_popularity.surprisal import ScoredDocument, ScoringMetadata


def make_metadata(**overrides: object) -> ScoringMetadata:
    defaults: dict[str, object] = {
        "model_id": "Qwen/Qwen3-1.7B-Base",
        "revision": "0" * 40,
        "tokenizer_id": "Qwen/Qwen3-1.7B-Base",
        "dtype": "bfloat16",
        "device": "cuda",
        "max_position_embeddings": 32768,
        "window_size": 2048,
        "context_prefix": 512,
        "transformers_version": "5.15.0",
        "torch_version": "2.13.0+cu126",
    }
    return ScoringMetadata(**{**defaults, **overrides})  # type: ignore[arg-type]


def make_document(n: int = 5) -> ScoredDocument:
    surprisal = np.arange(n, dtype=np.float32)
    surprisal[0] = np.nan
    return ScoredDocument(
        token_ids=np.arange(n, dtype=np.int32),
        surprisal=surprisal,
        metadata=make_metadata(),
        doc_id="doc-1",
        extra={"source": "test"},
    )


def test_roundtrip_preserves_values_and_provenance(tmp_path: Path) -> None:
    original = make_document()
    path = tmp_path / "doc.npz"
    original.save(path)
    loaded = ScoredDocument.load(path)

    np.testing.assert_array_equal(loaded.token_ids, original.token_ids)
    np.testing.assert_array_equal(loaded.surprisal, original.surprisal)
    assert loaded.metadata == original.metadata
    assert loaded.doc_id == original.doc_id
    assert loaded.extra == original.extra


def test_first_position_must_be_undefined() -> None:
    with pytest.raises(ValueError, match="no preceding context"):
        ScoredDocument(
            token_ids=np.zeros(3, dtype=np.int32),
            surprisal=np.zeros(3, dtype=np.float32),
            metadata=make_metadata(),
        )


def test_mismatched_lengths_are_rejected() -> None:
    surprisal = np.full(4, np.nan, dtype=np.float32)
    with pytest.raises(ValueError, match="same shape"):
        ScoredDocument(
            token_ids=np.zeros(3, dtype=np.int32),
            surprisal=surprisal,
            metadata=make_metadata(),
        )


def test_scored_drops_the_undefined_first_position() -> None:
    doc = make_document(n=4)
    np.testing.assert_array_equal(doc.scored, np.array([1.0, 2.0, 3.0], dtype=np.float32))


def test_comparability_key_separates_incompatible_settings() -> None:
    baseline = make_metadata()
    assert baseline.comparability_key() == make_metadata().comparability_key()
    for field, value in [
        ("model_id", "Qwen/Qwen3-4B-Base"),
        ("revision", "1" * 40),
        ("dtype", "float16"),
        ("window_size", 4096),
        ("context_prefix", 1024),
    ]:
        assert make_metadata(**{field: value}).comparability_key() != baseline.comparability_key()


def test_device_does_not_affect_comparability() -> None:
    # Where the forward pass ran is provenance, not a reason to refuse pooling.
    assert make_metadata(device="cpu").comparability_key() == make_metadata().comparability_key()
