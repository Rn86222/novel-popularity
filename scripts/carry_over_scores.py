"""Carry prose and surprisal from an earlier run to a new extraction version, where the text is
unchanged, so that only books whose text changed are scored again.

A book is carried over only if its new body has exactly the paragraphs of the earlier prose:
the sentence spans (which depend only on the paragraph texts) are reused and the chapters are
rebuilt from the new extraction. Its surprisal depends only on the text, which is then identical.
Each carried file records where it came from, and each run lists what was carried in
``carried_over.json``. Run compute_surprisal.py afterwards with the same arguments to fill in
the rest.

rye run python scripts/carry_over_scores.py --from-scores outputs/scores/<run> \
    --min-words 2500 --max-words 25000 --n-books 100000
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
from pathlib import Path

from tqdm import tqdm

from novel_popularity import pipeline
from novel_popularity.config import ensure_dir, output_dir, today
from novel_popularity.corpus import GutenbergCorpus, html_prose_label
from novel_popularity.corpus.gutenberg import html_path
from novel_popularity.corpus.gutenberg_html import EXTRACTION_VERSION, extract_body
from novel_popularity.corpus.prose import PARAGRAPH_SEPARATOR, Span, assemble
from novel_popularity.surprisal.types import ScoredDocument

logger = logging.getLogger(__name__)


def carry_prose(old: pipeline.StoredProse, label: str) -> pipeline.StoredProse | None:
    """The earlier prose under the new label, if the new body has the same paragraphs."""
    extraction = extract_body(html_path(old.text_id).read_text(encoding="utf-8"))
    paragraphs = [p for _, chapter in extraction.chapters for p in chapter]
    if PARAGRAPH_SEPARATOR.join(paragraphs) != old.text or len(paragraphs) != len(old.paragraphs):
        return None
    if [old.text[s:e] for s, e in old.paragraphs] != paragraphs:
        return None
    relative: list[list[Span]] = []
    sentences = iter(old.sentences)
    pending = next(sentences, None)
    for start, end in old.paragraphs:
        spans = []
        while pending is not None and pending[1] <= end:
            spans.append((pending[0] - start, pending[1] - start))
            pending = next(sentences, None)
        relative.append(spans)
    prose = assemble(
        extraction.chapters,
        lambda _: relative,
        source_chars=extraction.source_chars,
        report={"carried_from": old.label},
    )
    if not extraction.chaptered:
        prose = dataclasses.replace(prose, chapters=())
    settings = {**old.settings, "extraction": EXTRACTION_VERSION}
    return pipeline.StoredProse(
        text_id=old.text_id,
        label=label,
        text=prose.text,
        sentences=prose.sentences,
        paragraphs=prose.paragraphs,
        chapters=prose.chapters,
        retention=prose.retention,
        settings=settings,
        report={**prose.report, "chaptered": extraction.chaptered},
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-scores", type=Path, required=True)
    parser.add_argument("--min-words", type=int, required=True)
    parser.add_argument("--max-words", type=int, required=True)
    parser.add_argument("--n-books", type=int, required=True)
    parser.add_argument("--date", default=today())
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    old_scores = args.from_scores.resolve()
    old_settings = json.loads((old_scores / "manifest.json").read_text(encoding="utf-8"))
    old_prose = output_dir() / "prose" / str(old_settings["settings"]["prose_run"])
    source = GutenbergCorpus(min_words=args.min_words, max_words=args.max_words)
    corpus = pipeline.build_corpus(source, args.n_books, date=args.date)
    label = html_prose_label()
    prose = pipeline.prose_run(label, corpus=source.label, date=args.date)
    prose_dir = ensure_dir(prose.save().directory)

    carried: list[int] = []
    for value in tqdm(corpus["text_id"], desc="carrying prose", unit="book"):
        text_id = int(value)
        old_path = old_prose / f"{text_id}.json"
        new_path = prose_dir / f"{text_id}.json"
        if new_path.exists() or not old_path.exists():
            continue
        new = carry_prose(pipeline.StoredProse.load(old_path), label)
        if new is not None:
            new.save(new_path)
            carried.append(text_id)
    (prose_dir / "carried_over.json").write_text(
        json.dumps({"from": old_prose.name, "text_ids": sorted(carried)}), encoding="utf-8"
    )
    logger.info("carried prose for %d of %d books", len(carried), len(corpus))

    old_surprisal = old_scores / "surprisal"
    sample = ScoredDocument.load(next(old_surprisal.glob("*.npz")))
    metadata = dataclasses.replace(sample.metadata, preprocessing=label)
    run = pipeline.scoring_run(metadata, prose_slug=prose.slug, date=args.date)
    destination = ensure_dir(pipeline.surprisal_dir(run.save()))
    scored: list[int] = []
    for text_id in carried:
        old_path = old_surprisal / f"{text_id}.npz"
        new_path = destination / f"{text_id}.npz"
        if new_path.exists() or not old_path.exists():
            continue
        document = ScoredDocument.load(old_path)
        dataclasses.replace(
            document,
            metadata=dataclasses.replace(document.metadata, preprocessing=label),
            extra={**document.extra, "carried_from": old_scores.name},
        ).save(new_path)
        scored.append(text_id)
    (run.directory / "carried_over.json").write_text(
        json.dumps({"from": old_scores.name, "text_ids": sorted(scored)}), encoding="utf-8"
    )
    logger.info("carried surprisal for %d books into %s", len(scored), run.directory)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
