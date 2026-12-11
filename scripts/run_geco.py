"""Do readers use distant context? Long- versus short-context surprisal on GECO.

    rye run python scripts/run_geco.py --fetch            # downloads, parses (CPU)
    rye run python scripts/run_geco.py --check            # tokenises and aligns (CPU)
    rye run python scripts/run_geco.py --score short      # GPU
    rye run python scripts/run_geco.py --score long       # GPU
    rye run python scripts/run_geco.py --analyse          # CPU

The design, and every choice the analysis makes, is fixed in
docs/GECO_LONG_CONTEXT.md.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from novel_popularity import geco
from novel_popularity.config import Run, resolve_run, today
from novel_popularity.power import detectable_gain
from novel_popularity.prediction import compare_feature_sets
from novel_popularity.surprisal import HFSurprisalScorer, ScoredDocument

logger = logging.getLogger(__name__)

MODEL = "Qwen/Qwen3-1.7B-Base"
REVISION = "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"
"""The revision the Gutenberg run used, so the short condition matches it."""

CONDITIONS: dict[str, tuple[int, int]] = {"short": (4096, 2048), "long": (32768, 30720)}
"""Window size and context prefix. Long is the model's full context."""

MIN_READERS = 5
N_BLOCKS = 10
N_BOOTSTRAP = 2000
SEED = 0
GAINS: tuple[float, ...] = (0.0, 0.0005, 0.001, 0.002, 0.003, 0.005, 0.01)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--fetch", action="store_true", help="download and parse the data")
    stage.add_argument("--check", action="store_true", help="tokenise and report the alignment")
    stage.add_argument("--score", choices=sorted(CONDITIONS), help="compute surprisal (GPU)")
    stage.add_argument("--analyse", action="store_true", help="fit and compare (CPU)")
    parser.add_argument("--n-repeats", type=int, default=40, help="draws per planted size")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def load_text() -> tuple[pd.DataFrame, geco.Text]:
    words = geco.presented_words(geco.load_reading())
    return words, geco.build_text(list(words["word"]), list(words["trial"]))


def run_for(text: geco.Text) -> Run:
    digest = hashlib.sha256(text.text.encode("utf-8")).hexdigest()
    settings: dict[str, object] = {
        "model_id": MODEL,
        "model_revision": REVISION,
        "text_sha256": digest,
    }
    return resolve_run("geco", settings, (f"{MODEL.split('/')[-1]}-{REVISION[:7]}",), date=today())


def surprisal_path(run: Run, condition: str) -> Path:
    window, prefix = CONDITIONS[condition]
    return run.directory / f"surprisal_w{window}-c{prefix}.npz"


def tokenise(text: geco.Text) -> tuple[np.ndarray, np.ndarray]:
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    encoded = tokenizer(text.text, add_special_tokens=False, return_offsets_mapping=True)
    ids = np.asarray(encoded["input_ids"], dtype=np.int32)
    return ids, geco.token_words(encoded["offset_mapping"], text)


def check(text: geco.Text, words: pd.DataFrame) -> None:
    ids, owner = tokenise(text)
    starts = geco.first_token(owner, len(words))
    print(f"{len(words)} words on {words['trial'].nunique()} screens, {len(ids)} tokens")
    print(f"words with no token of their own: {int((starts < 0).sum())}")
    floor = CONDITIONS["short"][0]
    print(f"words starting at token {floor} or later: {int((starts >= floor).sum())}")


def score(text: geco.Text, run: Run, condition: str, *, force: bool) -> None:
    path = surprisal_path(run, condition)
    if path.exists() and not force:
        print(f"{path} exists; --force to recompute")
        return
    window, prefix = CONDITIONS[condition]
    scorer = HFSurprisalScorer(
        MODEL, revision=REVISION, window_size=window, context_prefix=prefix, preprocessing="geco"
    )
    document = scorer.score(text.text, doc_id="geco-styles")
    run.save()
    document.save(path)
    print(f"wrote {path}")


def analyse(text: geco.Text, words: pd.DataFrame, run: Run, n_repeats: int) -> None:
    ids, owner = tokenise(text)
    short, long = (ScoredDocument.load(surprisal_path(run, c)) for c in ("short", "long"))
    for document in (short, long):
        if not np.array_equal(document.token_ids, ids):
            raise SystemExit("scored tokens differ from the tokenisation used to align them")

    n_words = len(words)
    table = geco.analysis_table(
        words,
        geco.sum_by_word(owner, short.surprisal.astype(np.float64), n_words),
        geco.sum_by_word(owner, long.surprisal.astype(np.float64), n_words),
        geco.first_token(owner, n_words),
        geco.load_reading(),
        geco.load_subtlex(),
        min_readers=MIN_READERS,
        min_token=CONDITIONS["short"][0],
        n_blocks=N_BLOCKS,
    )
    table.to_parquet(run.directory / "words.parquet")

    baseline = [*geco.PREDICTORS, *(f"prev_{name}" for name in geco.PREDICTORS)]
    sets = {"baseline": baseline, "with_delta": [*baseline, *geco.ADDED]}
    observed, curves = [], []
    for measure in ("gaze", "total"):
        for subset in ("first_occurrence", "all"):
            frame = table[table["usable"]]
            if subset == "first_occurrence":
                frame = frame[frame["first_occurrence"]]
            outcome = f"{measure}_mean"
            report = compare_feature_sets(
                frame,
                sets,
                outcome=outcome,
                group_column="trial",
                fold_column="block",
                n_folds=N_BLOCKS,
                n_bootstrap=N_BOOTSTRAP,
                baseline="baseline",
                seed=SEED,
            )
            observed.append(report.assign(measure=measure, subset=subset))
            curve = detectable_gain(
                frame,
                baseline,
                outcome=outcome,
                block_columns=list(geco.ADDED),
                group_column="trial",
                fold_column="block",
                gains=GAINS,
                n_repeats=n_repeats,
                n_folds=N_BLOCKS,
                seed=SEED,
            )
            curves.append(curve.assign(measure=measure, subset=subset))
            print(report.to_string(index=False))

    pd.concat(observed).to_csv(run.directory / "observed.csv", index=False)
    pd.concat(curves).to_csv(run.directory / "power_curve.csv", index=False)
    print(f"wrote results into {run.directory}")


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.fetch:
        for path in geco.fetch(force=args.force):
            print(f"have {path}")
        print(f"parsed into {geco.prepare_reading(force=args.force)}")
        return 0

    words, text = load_text()
    run = run_for(text)
    print(f"=== run: {run.directory}")
    if args.check:
        check(text, words)
    elif args.score:
        score(text, run, args.score, force=args.force)
    else:
        analyse(text, words, run, args.n_repeats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
