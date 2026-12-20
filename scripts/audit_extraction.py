"""Measure what the body extraction keeps and loses for every candidate book.

For each catalogue candidate with HTML, records the extracted body and how much prose
(paragraphs of 40 words or more) the extraction left out, and where. Comparing two runs of
this script shows what a rule change did to every book. Results go to
outputs/measurements/extraction_audit/<extraction version>/.

rye run python scripts/audit_extraction.py
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import Counter
from multiprocessing import Pool

import pandas as pd

from novel_popularity.config import ensure_dir, output_dir
from novel_popularity.corpus.gutenberg import (
    _manifest_digests,
    candidate_novels,
    html_dir,
    html_path,
)
from novel_popularity.corpus.gutenberg_html import (
    _MIN_OPENING_WORDS,
    EXTRACTION_VERSION,
    _blocks,
    _drop_noise,
    _parse,
    _restore_drop_capitals,
    _strip_notes,
    extract_body,
)

PROCESSES = 16


def _prose_paragraphs(document: str) -> list[str]:
    """Every paragraph of 40 words or more after noise is dropped, in document order."""
    body, _ = _parse(document)
    _restore_drop_capitals(body)
    _drop_noise(body, Counter())
    # The same clean-up as the body's, so that a kept paragraph matches its text in the body.
    paragraphs = [
        _strip_notes([text], Counter())
        for kind, _, text in _blocks(body)
        if kind == "paragraph" and len(text.split()) >= _MIN_OPENING_WORDS
    ]
    return [p[0] for p in paragraphs if p]


def audit(text_id: int) -> dict[str, object]:
    document = html_path(text_id).read_text(encoding="utf-8")
    extraction = extract_body(document)
    kept = [p for _, paragraphs in extraction.chapters for p in paragraphs]
    kept_set = set(kept)
    prose = _prose_paragraphs(document)
    in_body = [p in kept_set for p in prose]
    first = next((i for i, k in enumerate(in_body) if k), len(prose))
    last = max((i for i, k in enumerate(in_body) if k), default=-1)
    lost_before = sum(len(p) for p, k in zip(prose[:first], in_body[:first], strict=True) if not k)
    lost_after = sum(len(p) for p, k in zip(prose[last + 1 :], in_body[last + 1 :], strict=True))
    lost_inside = sum(
        len(p)
        for p, k in zip(prose[first : last + 1], in_body[first : last + 1], strict=True)
        if not k
    )
    text = "\n".join(kept)
    return {
        "text_id": text_id,
        "source_chars": extraction.source_chars,
        "body_chars": len(text),
        "n_chars": sum(len(p) for p in kept),
        "n_words": len(text.split()),
        "failure": extraction.failure,
        "chaptered": extraction.chaptered,
        "n_chapters": len(extraction.chapters),
        "chapter_titles": json.dumps([t for t, _ in extraction.chapters], ensure_ascii=False),
        "dropped_sections": json.dumps(list(extraction.dropped_sections), ensure_ascii=False),
        "removed_chars": json.dumps(extraction.removed_chars),
        "restarts_under_new_title": extraction.restarts_under_new_title,
        "bylines_in_body": extraction.bylines_in_body,
        "dropped_prose_words": extraction.dropped_prose_words,
        "prose_chars": sum(len(p) for p in prose),
        "lost_before": lost_before,
        "lost_inside": lost_inside,
        "lost_after": lost_after,
        "body": text,
    }


def _write_profiles(frame: pd.DataFrame) -> None:
    """Leave the selection's cache of body profiles filled, so it need not extract again."""
    digests = _manifest_digests()
    columns = ["n_chars", "n_words", "failure", "restarts_under_new_title", "bylines_in_body"]
    profiles = frame[["text_id", *columns]].assign(
        sha256=frame["text_id"].map(digests), extraction=EXTRACTION_VERSION
    )
    profiles.to_parquet(html_dir() / "profiles.parquet", index=False)
    logging.info("wrote %d body profiles for the selection", len(profiles))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="audit only the first N books")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    candidates = candidate_novels()
    ids = [int(t) for t in candidates["text_id"] if html_path(int(t)).exists()]
    if args.limit is not None:
        ids = ids[: args.limit]
    logging.info("auditing %d books with %s", len(ids), EXTRACTION_VERSION)
    started = time.monotonic()
    records = []
    with Pool(PROCESSES) as pool:
        for index, record in enumerate(pool.imap(audit, ids, chunksize=10), start=1):
            records.append(record)
            if index % 500 == 0:
                logging.info("%d / %d books, %.0f s", index, len(ids), time.monotonic() - started)
    frame = pd.DataFrame(records).merge(
        candidates[["text_id", "title", "author"]].astype({"text_id": int}), on="text_id"
    )
    audits = output_dir() / "measurements" / "extraction_audit"
    destination = ensure_dir(audits / EXTRACTION_VERSION)
    name = "audit.parquet" if args.limit is None else f"audit_first{args.limit}.parquet"
    frame.to_parquet(destination / name, index=False)
    if args.limit is None:
        _write_profiles(frame)
    logging.info("wrote %s in %.0f s", destination / name, time.monotonic() - started)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
