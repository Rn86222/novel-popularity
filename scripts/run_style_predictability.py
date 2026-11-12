"""Is the surprisal-rating relation carried by word rarity or by prediction from context?

    rye run python scripts/run_style_predictability.py --measure      # U and G per book (CPU)
    rye run python scripts/run_style_predictability.py --check        # before ratings
    rye run python scripts/run_style_predictability.py --analyse --min-english 0.xx

Every choice is fixed in docs/STYLE_PREDICTABILITY.md.
"""

from __future__ import annotations

import argparse
import logging
import re
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import statsmodels.formula.api as smf
from transformers import AutoTokenizer

from novel_popularity.config import Run, output_dir, resolve_run, today
from novel_popularity.geco import load_subtlex
from novel_popularity.power import detectable_gain, smallest_detectable
from novel_popularity.prediction import compare_feature_sets
from novel_popularity.shrinkage import shrink, variance_components
from novel_popularity.surprisal import ScoredDocument
from novel_popularity.words import Lexicon, TokenTable, book_split, lexicon_share, split_words

logger = logging.getLogger(__name__)

SCORES = "2026-08-22_qwen3-1.7b-base-ea980cb_w4096-c2048_sentences-sat-12l-sm-d70c72a"
MODEL = "Qwen/Qwen3-1.7B-Base"
REVISION = "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"
WINDOW = 4096
"""The scoring context: a word last seen further back is out of the model's sight."""

VARIANTS: dict[str, tuple[int | None, bool]] = {
    "main": (WINDOW, False),
    "window1024": (1024, False),
    "no_window": (None, False),
    "folded": (WINDOW, True),
}
"""Name: (repeat window, fold case)."""

READABILITY = [
    "words_per_sentence",
    "chars_per_word",
    "syllables_per_word",
    "flesch_reading_ease",
    "long_word_rate",
    "type_token_ratio",
    "hapax_rate",
    "quote_rate",
]
DIALECT_QUANTILE = 0.05
"""Books in this lowest share of lexicon coverage, among those kept, count as dialect."""
SEED = 0
N_BOOTSTRAP = 2000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    stage = parser.add_mutually_exclusive_group(required=True)
    stage.add_argument("--measure", action="store_true")
    stage.add_argument("--check", action="store_true")
    stage.add_argument("--analyse", action="store_true")
    parser.add_argument(
        "--min-english", type=float, help="lexicon coverage below which a book is dropped"
    )
    parser.add_argument("--n-repeats", type=int, default=40)
    return parser.parse_args()


def scores_dir() -> Path:
    return output_dir() / "scores" / SCORES


def run_dir() -> Run:
    settings: dict[str, object] = {
        "scores": SCORES,
        "model_revision": REVISION,
        "variants": {k: [w, f] for k, (w, f) in VARIANTS.items()},
    }
    return resolve_run("style_predictability", settings, ("qwen3-1.7b-base-ea980cb",), date=today())


def token_table() -> TokenTable:
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    return TokenTable.from_texts([str(tokenizer.decode([i])) for i in range(len(tokenizer))])


def measure(run: Run) -> None:
    started = time.time()
    table = token_table()
    paths = sorted((scores_dir() / "surprisal").glob("*.npz"))
    print(f"{len(paths)} books", flush=True)

    def keys(fold: bool) -> Iterator[npt.NDArray[np.uint64]]:
        for path in paths:
            ids = ScoredDocument.load(path).token_ids.astype(np.int64)
            yield split_words(ids, table, fold_case=fold).keys

    lexicons = {fold: Lexicon.from_books(keys(fold)) for fold in (False, True)}
    print(f"[{time.time() - started:.0f}s] lexicons built", flush=True)
    known = set(load_subtlex().index)
    rows = []
    for i, path in enumerate(paths):
        document = ScoredDocument.load(path)
        book = int(path.stem)
        ids = document.token_ids.astype(np.int64)
        surprisal = document.surprisal.astype(np.float64)
        row: dict[str, float | int] = {
            "gutenberg_id": book,
            "lexicon_share": lexicon_share(ids, table, known),
        }
        for name, (window, fold) in VARIANTS.items():
            split = book_split(ids, surprisal, table, lexicons[fold], window=window, fold_case=fold)
            row.update({f"{key}_{name}": value for key, value in split.items()})
        rows.append(row)
        if i % 250 == 0:
            print(f"[{time.time() - started:.0f}s] {i} books", flush=True)
    run.save()
    path = run.directory / "measures.parquet"
    pd.DataFrame(rows).to_parquet(path)
    print(f"wrote {path}")


def load_frame(run: Run) -> pd.DataFrame:
    features = pd.read_parquet(scores_dir() / "pilot_features.parquet")
    measures = pd.read_parquet(run.directory / "measures.parquet")
    readability = pd.read_parquet(output_dir() / "readability.parquet")
    frame = features.merge(measures, on="gutenberg_id").merge(
        readability, on="gutenberg_id", how="left"
    )
    rated = frame["ratings_count"] > 0
    components = variance_components(
        frame.loc[rated, "average_rating"].to_numpy(), frame.loc[rated, "ratings_count"].to_numpy()
    )
    frame["rating_shrunk"] = np.nan
    frame.loc[rated, "rating_shrunk"] = shrink(
        frame.loc[rated, "average_rating"].to_numpy(),
        frame.loc[rated, "ratings_count"].to_numpy(),
        components,
    )
    juvenile = frame["subjects"].fillna("").str.contains("Juvenile", case=False)
    frame["juvenile"] = (juvenile | frame["genre"].isin(["children", "young-adult"])).astype(float)
    genres = pd.get_dummies(frame["genre"], prefix="genre", drop_first=True, dtype=float)
    # Formula terms must be identifiers; Goodreads genre names hold commas and spaces.
    genres.columns = [re.sub(r"\W+", "_", c) for c in genres.columns]
    return pd.concat([frame, genres], axis=1)


def baseline_columns(frame: pd.DataFrame) -> list[str]:
    genres = sorted(c for c in frame.columns if c.startswith("genre_") and c != "genre_shelf_count")
    return ["n_tokens", "original_publication_year", "juvenile", *genres, *READABILITY]


def check(run: Run) -> None:
    frame = load_frame(run)
    share = frame["lexicon_share"]
    print("lexicon coverage quantiles:")
    print(share.quantile([0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.5]).round(3).to_string())
    print("\nlowest coverage:")
    print(
        frame.nsmallest(40, "lexicon_share")[
            ["title", "lexicon_share", "U_main", "G_main"]
        ].to_string()
    )
    print(f"\nsplit-half r, G: {frame['G_even_main'].corr(frame['G_odd_main']):.3f}")
    print(f"split-half r, U: {frame['U_even_main'].corr(frame['U_odd_main']):.3f}")


def compare(frame: pd.DataFrame, base: list[str], u: str, g: str) -> pd.DataFrame:
    sets = {
        "baseline": base,
        "baseline+U": [*base, u],
        "baseline+G": [*base, g],
        "baseline+U+G": [*base, u, g],
    }
    reports = []
    for over in ("baseline", "baseline+U", "baseline+G"):
        report = compare_feature_sets(
            frame, sets, outcome="rating_shrunk", baseline=over, n_bootstrap=N_BOOTSTRAP, seed=SEED
        )
        reports.append(report.assign(over=over))
    return pd.concat(reports)


def coefficients(frame: pd.DataFrame, base: list[str], u: str, g: str) -> pd.DataFrame:
    data = frame[[*base, u, g, "rating_shrunk", "author_id"]].dropna().copy()
    for column in (u, g):
        data[column] = (data[column] - data[column].mean()) / data[column].std()
    model = smf.ols(f"rating_shrunk ~ {u} + {g} + " + " + ".join(base), data=data).fit(
        cov_type="cluster", cov_kwds={"groups": data["author_id"].astype(str)}
    )
    interval = model.conf_int()
    return pd.DataFrame(
        {
            "term": ["U", "G"],
            "stars_per_sd": [model.params[u], model.params[g]],
            "ci_low": [interval.loc[u, 0], interval.loc[g, 0]],
            "ci_high": [interval.loc[u, 1], interval.loc[g, 1]],
            "p": [model.pvalues[u], model.pvalues[g]],
            "n_books": len(data),
        }
    )


def analyse(run: Run, min_english: float, n_repeats: int) -> None:
    frame = load_frame(run)
    kept = frame[frame["lexicon_share"] >= min_english]
    print(f"kept {len(kept)} of {len(frame)} books at lexicon coverage >= {min_english}")
    base = baseline_columns(kept)

    gains, coefs = [], []
    subsets = {
        "main": kept,
        "no_juvenile": kept[kept["juvenile"] == 0],
        "no_dialect": kept[
            kept["lexicon_share"] > kept["lexicon_share"].quantile(DIALECT_QUANTILE)
        ],
        "min_english_minus": frame[frame["lexicon_share"] >= min_english - 0.05],
        "min_english_plus": frame[frame["lexicon_share"] >= min_english + 0.05],
    }
    cases = [(name, subset, "main") for name, subset in subsets.items()]
    cases += [(variant, kept, variant) for variant in VARIANTS if variant != "main"]
    for name, subset, variant in cases:
        u, g = f"U_{variant}", f"G_{variant}"
        columns = [c for c in base if (subset[c] != subset[c].iloc[0]).any()]
        gains.append(compare(subset, columns, u, g).assign(case=name))
        coefs.append(coefficients(subset, columns, u, g).assign(case=name))
        print(f"\n=== {name} ===")
        print(
            gains[-1][
                [
                    "over",
                    "feature_set",
                    "gain_over_baseline",
                    "gain_ci_low",
                    "gain_ci_high",
                    "n_books",
                ]
            ].to_string(index=False)
        )
        print(coefs[-1].to_string(index=False))

    curves, limits = [], []
    for added, other in (("G_main", "U_main"), ("U_main", "G_main")):
        curve = detectable_gain(
            kept,
            [*base, other],
            outcome="rating_shrunk",
            block_columns=[added],
            n_repeats=n_repeats,
            seed=SEED,
        )
        curves.append(curve.assign(added=added))
        limits.append({"added": added, "smallest_detectable_gain": smallest_detectable(curve)})
        threshold = limits[-1]["smallest_detectable_gain"]
        print(f"{added} over baseline + {other}: 80% power at an added R2 of {threshold:.4f}")

    pd.concat(gains).to_csv(run.directory / "gains.csv", index=False)
    pd.concat(coefs).to_csv(run.directory / "coefficients.csv", index=False)
    pd.concat(curves).to_csv(run.directory / "power_curve.csv", index=False)
    pd.DataFrame(limits).to_csv(run.directory / "power_threshold.csv", index=False)
    print(f"wrote results into {run.directory}")


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    run = run_dir()
    print(f"=== run: {run.directory}")
    if args.measure:
        measure(run)
    elif args.check:
        check(run)
    else:
        if args.min_english is None:
            raise SystemExit(
                "--min-english is required; fix it from --check before looking at ratings"
            )
        analyse(run, args.min_english, args.n_repeats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
