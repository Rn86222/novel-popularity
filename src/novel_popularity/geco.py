"""GECO: fourteen English readers' eye movements over one whole novel.

Cop, Dirix, Drieghe & Duyck (2017), "Presenting GECO: An eyetracking corpus of
monolingual and bilingual sentence reading", Behavior Research Methods 49: 602-615.
Word frequencies are SUBTLEX-US: Brysbaert & New (2009), Behavior Research Methods
41: 977-990.

The text is rebuilt from the reading data, not from ``EnglishMaterial.xlsx``: the
material sheet drops 2,048 of the 56,410 words on screen and strips their
punctuation, while the reading data lists every word as displayed.
"""

from __future__ import annotations

import io
import logging
import string
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from novel_popularity.config import data_dir
from novel_popularity.download import fetch_file

logger = logging.getLogger(__name__)

GECO_URL = "https://expsy.ugent.be/downloads/geco/files/"
READING_FILE = "MonolingualReadingData.xlsx"
SUBTLEX_URL = (
    "https://www.ugent.be/pp/experimentele-psychologie/en/research/documents/subtlexus/"
    "subtlexus2.zip"
)
SUBTLEX_MEMBER = "SUBTLEXus74286wordstextversion.txt"

READING_COLUMNS: tuple[str, ...] = (
    "PP_NR",
    "PART",
    "TRIAL",
    "WORD_ID_WITHIN_TRIAL",
    "WORD_ID",
    "WORD",
    "WORD_FIRST_FIX_PROGRESSIVE",
    "WORD_FIXATION_COUNT",
    "WORD_GAZE_DURATION",
    "WORD_TOTAL_READING_TIME",
)

# Curly quotes, em and en dashes, ellipsis: written as escapes because they look like ASCII.
_PUNCTUATION = string.punctuation + "\u2018\u2019\u201c\u201d\u2014\u2013\u2026"

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]


def geco_dir() -> Path:
    return data_dir() / "geco"


def subtlex_dir() -> Path:
    return data_dir() / "subtlex_us"


def fetch(*, force: bool = False) -> tuple[Path, Path]:
    """Download the English reading data and the SUBTLEX-US text version."""
    reading = fetch_file(GECO_URL + READING_FILE, geco_dir() / "raw" / READING_FILE, force=force)
    subtlex = fetch_file(SUBTLEX_URL, subtlex_dir() / "raw" / "subtlexus2.zip", force=force)
    return reading, subtlex


def reading_cache() -> Path:
    return geco_dir() / "monolingual_reading.parquet"


def prepare_reading(*, force: bool = False) -> Path:
    """Convert the reading spreadsheet to parquet; parsing the .xlsx takes minutes."""
    destination = reading_cache()
    if destination.exists() and not force:
        return destination
    source = geco_dir() / "raw" / READING_FILE
    logger.info("parsing %s", source)
    frame = parse_reading(source)
    frame.to_parquet(destination)
    return destination


def parse_reading(source: Path) -> pd.DataFrame:
    """Every cell as text. Default NA parsing would turn the word "null" into a missing value."""
    return pd.read_excel(
        source,
        sheet_name="DATA",
        usecols=list(READING_COLUMNS),
        dtype=str,
        keep_default_na=False,
        na_values=[],
    )


def load_reading(path: Path | None = None) -> pd.DataFrame:
    """Reading data with measures as numbers; ``.`` (no fixation) becomes NaN."""
    frame = pd.read_parquet(path or reading_cache())
    numeric = [
        "PART",
        "TRIAL",
        "WORD_ID_WITHIN_TRIAL",
        "WORD_FIRST_FIX_PROGRESSIVE",
        "WORD_FIXATION_COUNT",
        "WORD_GAZE_DURATION",
        "WORD_TOTAL_READING_TIME",
    ]
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column].replace({".": np.nan, "": np.nan}))
    return frame


def presented_words(reading: pd.DataFrame) -> pd.DataFrame:
    """One row per word on screen, in reading order, with its screen (trial)."""
    words = (
        reading.drop_duplicates("WORD_ID")
        .sort_values(["PART", "TRIAL", "WORD_ID_WITHIN_TRIAL"])
        .reset_index(drop=True)
    )
    return pd.DataFrame(
        {
            "word_id": words["WORD_ID"].to_numpy(),
            "word": words["WORD"].astype(str).to_numpy(),
            "trial": (
                words["PART"].astype(int).astype(str) + "-" + words["TRIAL"].astype(int).astype(str)
            ).to_numpy(),
        }
    )


@dataclass(frozen=True)
class Text:
    """The novel as one string, with each word's character span."""

    text: str
    starts: IntArray
    ends: IntArray


def build_text(words: Sequence[str], trials: Sequence[str]) -> Text:
    """Words joined by spaces within a screen and by newlines between screens."""
    if len(words) != len(trials):
        raise ValueError(f"{len(words)} words but {len(trials)} trial labels")
    pieces: list[str] = []
    starts = np.empty(len(words), dtype=np.int64)
    ends = np.empty(len(words), dtype=np.int64)
    position = 0
    for i, (word, trial) in enumerate(zip(words, trials, strict=True)):
        if i > 0:
            separator = " " if trial == trials[i - 1] else "\n"
            pieces.append(separator)
            position += 1
        starts[i] = position
        pieces.append(word)
        position += len(word)
        ends[i] = position
    return Text("".join(pieces), starts, ends)


def token_words(offsets: Sequence[tuple[int, int]], text: Text) -> IntArray:
    """Index of the word each token belongs to.

    A token goes to the word holding its first non-space character, so a screen's
    final ".\n" stays with the word it ends. A token of whitespace only goes to the
    word that follows it.
    """
    owner = np.empty(len(text.text), dtype=np.int64)
    next_word = 0
    for position in range(len(text.text)):
        while next_word < len(text.ends) and text.ends[next_word] <= position:
            next_word += 1
        owner[position] = min(next_word, len(text.ends) - 1)

    def anchor(start: int, end: int) -> int:
        span = text.text[start:end]
        stripped = len(span) - len(span.lstrip())
        return start + stripped if stripped < len(span) else end - 1

    return np.array([owner[anchor(start, end)] for start, end in offsets], dtype=np.int64)


def sum_by_word(token_word: IntArray, values: FloatArray, n_words: int) -> FloatArray:
    """Sum of token values per word; NaN where any token is NaN or none is assigned."""
    total = np.bincount(token_word, weights=np.nan_to_num(values), minlength=n_words)
    count = np.bincount(token_word, minlength=n_words)
    undefined = np.bincount(token_word, weights=np.isnan(values).astype(float), minlength=n_words)
    total[(count == 0) | (undefined > 0)] = np.nan
    return total.astype(np.float64)


def first_token(token_word: IntArray, n_words: int) -> IntArray:
    """Position in the token sequence where each word starts; -1 if it has no token."""
    first = np.full(n_words, -1, dtype=np.int64)
    for position in range(token_word.shape[0] - 1, -1, -1):
        first[token_word[position]] = position
    return first


def normalise(word: str) -> str:
    """Lowercase, without punctuation at either end."""
    return word.strip(_PUNCTUATION).lower()


def repetition(forms: Sequence[str]) -> pd.DataFrame:
    """For each word, how often its form appeared before and how many words ago."""
    seen: dict[str, tuple[int, int]] = {}
    prior = np.zeros(len(forms), dtype=np.int64)
    since = np.full(len(forms), np.nan)
    for i, form in enumerate(forms):
        if form in seen:
            count, last = seen[form]
            prior[i] = count
            since[i] = i - last
        seen[form] = (prior[i] + 1, i)
    return pd.DataFrame({"prior_count": prior, "words_since_last": since})


def load_subtlex(path: Path | None = None) -> pd.Series[float]:
    """``Lg10WF`` by lowercase word: log10(FREQcount + 1), with case variants pooled first."""
    archive = path or subtlex_dir() / "raw" / "subtlexus2.zip"
    with zipfile.ZipFile(archive) as zf:
        raw = zf.read(SUBTLEX_MEMBER).decode("ascii")
    frame = pd.read_csv(io.StringIO(raw), sep="\t", keep_default_na=False)
    counts = frame.assign(word=frame["Word"].str.lower()).groupby("word")["FREQcount"].sum()
    return pd.Series(
        np.log10(counts.to_numpy(dtype=np.float64) + 1), index=counts.index, name="lg10wf"
    )


def reader_means(reading: pd.DataFrame, measure: str) -> pd.DataFrame:
    """Mean over readers per word, and how many readers it averages.

    ``gaze`` keeps only fixations made on the first pass; a word first fixated
    after the eyes had passed it carries a gaze duration from a regression.
    """
    if measure == "gaze":
        valid = reading[reading["WORD_FIRST_FIX_PROGRESSIVE"] == 1]
        column = "WORD_GAZE_DURATION"
    elif measure == "total":
        valid = reading[reading["WORD_FIXATION_COUNT"] > 0]
        column = "WORD_TOTAL_READING_TIME"
    else:
        raise ValueError(f"unknown measure {measure!r}; expected 'gaze' or 'total'")
    grouped = valid.dropna(subset=[column]).groupby("WORD_ID")[column]
    return pd.DataFrame({f"{measure}_mean": grouped.mean(), f"{measure}_n": grouped.size()})


PREDICTORS: tuple[str, ...] = (
    "surprisal_short",
    "length",
    "lg10wf",
    "seen_before",
    "log_prior_count",
    "log_words_since_last",
)
"""Baseline columns; each also enters for the preceding word, as ``prev_<name>``."""

ADDED: tuple[str, ...] = ("delta", "prev_delta")


def analysis_table(
    words: pd.DataFrame,
    surprisal_short: FloatArray,
    surprisal_long: FloatArray,
    start_token: IntArray,
    reading: pd.DataFrame,
    frequency: pd.Series[float],
    *,
    min_readers: int,
    min_token: int,
    n_blocks: int,
) -> pd.DataFrame:
    """One row per word on screen: predictors, reading-time means, and whether it is analysed.

    ``delta`` is surprisal under the short context minus under the long one: how much
    more predictable distant text makes the word. A word is analysed when it and the
    word before it on the same screen both have every predictor, it is neither first
    nor last on its screen, and enough readers contribute to the mean.
    """
    forms = [normalise(word) for word in words["word"]]
    repeated = repetition(forms)
    table = pd.DataFrame(
        {
            "word_id": words["word_id"].to_numpy(),
            "word": words["word"].to_numpy(),
            "form": forms,
            "trial": words["trial"].to_numpy(),
            "start_token": start_token,
            "surprisal_short": surprisal_short,
            "surprisal_long": surprisal_long,
            "delta": surprisal_short - surprisal_long,
            "length": [len(form) for form in forms],
            "lg10wf": frequency.reindex(forms).to_numpy(dtype=np.float64),
            "prior_count": repeated["prior_count"].to_numpy(),
            "seen_before": (repeated["prior_count"] > 0).astype(float).to_numpy(),
            "log_prior_count": np.log1p(repeated["prior_count"].to_numpy()),
            "log_words_since_last": np.log1p(repeated["words_since_last"].fillna(0).to_numpy()),
        }
    )

    usable = (
        pd.Series([form.isascii() and form.isalpha() for form in forms])
        & (table["start_token"] >= min_token)
        & table[["surprisal_short", "surprisal_long", "lg10wf"]].notna().all(axis=1)
    )
    same_trial_as_previous = table["trial"].eq(table["trial"].shift(1))
    same_trial_as_next = table["trial"].eq(table["trial"].shift(-1))
    previous_usable = usable.shift(1, fill_value=False) & same_trial_as_previous
    table["usable"] = usable & previous_usable & same_trial_as_next

    for name in (*PREDICTORS, "delta"):
        table[f"prev_{name}"] = table[name].shift(1)

    for measure in ("gaze", "total"):
        means = reader_means(reading, measure).reindex(table["word_id"])
        enough = means[f"{measure}_n"].to_numpy() >= min_readers
        table[f"{measure}_n"] = means[f"{measure}_n"].fillna(0).to_numpy()
        table[f"{measure}_mean"] = np.where(enough, means[f"{measure}_mean"].to_numpy(), np.nan)

    trial_order = pd.factorize(table["trial"])[0]
    n_trials = int(trial_order.max()) + 1
    table["block"] = trial_order * n_blocks // n_trials
    table["first_occurrence"] = table["prior_count"] == 0
    return table
