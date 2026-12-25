from pathlib import Path

import numpy as np

from novel_popularity.surprisal import ScoredDocument
from tests.surprisal.scoring_metadata import make_metadata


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


def test_entropy_survives_the_roundtrip_and_is_absent_unless_stored(tmp_path: Path) -> None:
    plain = make_document()
    with_entropy = ScoredDocument(
        token_ids=plain.token_ids,
        surprisal=plain.surprisal,
        metadata=plain.metadata,
        entropy=np.linspace(0, 1, 5, dtype=np.float32),
    )
    with_entropy.save(tmp_path / "e.npz")
    plain.save(tmp_path / "p.npz")
    loaded = ScoredDocument.load(tmp_path / "e.npz").entropy
    assert loaded is not None
    np.testing.assert_array_equal(loaded, with_entropy.entropy)
    assert ScoredDocument.load(tmp_path / "p.npz").entropy is None
