"""Classical readability, to find out whether surprisal is measuring anything new.

Surprisal level is the one large effect this project has: books a language model
finds predictable are rated higher, and it survives genre, reach and author.
"Predictable" invites the reading "easy to read", and if that reading is right
then a century-old readability index should account for it and the finding is
one that Flesch published in 1948.

So these features exist to be given the first chance at the outcome. Surprisal
earns its place only by adding something after they are in the model.

Everything here is computed offline from the text itself — no frequency list, no
corpus of norms — so that it runs on the same prose that was scored rather than
on a re-fetched or re-cleaned version. Syllables are counted by vowel groups,
which is the standard approximation Flesch implementations use and is wrong in
the same direction for every book.
"""

from __future__ import annotations

import re

import numpy as np

_SENTENCE_END = re.compile(r"[.!?]+[\s\"')\]]*")
_WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")
_VOWEL_GROUP = re.compile(r"[aeiouy]+")

LONG_WORD_CHARS = 7
"""Gunning-fog style cutoff. Counting characters rather than syllables because
the syllable estimate is the noisiest part of the calculation."""

TTR_WINDOW = 1_000
"""Words per window for the type-token ratio. A ratio over a whole novel is
mostly a measure of its length — vocabulary saturates — so it is averaged over
fixed windows instead, which is the standard fix (MATTR)."""


def _syllables(word: str) -> int:
    """Vowel groups, with a silent trailing 'e' removed. At least one."""
    lowered = word.lower()
    if lowered.endswith("e") and len(lowered) > 2:
        lowered = lowered[:-1]
    return max(len(_VOWEL_GROUP.findall(lowered)), 1)


def readability_features(text: str) -> dict[str, float]:
    """Classical readability statistics for one book's prose.

    Returns NaN throughout for text with no sentences or no words rather than
    dividing by zero, so that a degenerate document is visibly missing instead of
    contributing an arbitrary value.
    """
    words = _WORD.findall(text)
    n_sentences = len(_SENTENCE_END.findall(text))
    if not words or n_sentences == 0:
        return dict.fromkeys(
            (
                "words_per_sentence",
                "chars_per_word",
                "syllables_per_word",
                "flesch_reading_ease",
                "long_word_rate",
                "type_token_ratio",
                "hapax_rate",
                "quote_rate",
            ),
            float("nan"),
        )

    lengths = np.array([len(w) for w in words], dtype=np.float64)
    syllables = np.array([_syllables(w) for w in words], dtype=np.float64)
    words_per_sentence = len(words) / n_sentences
    syllables_per_word = float(syllables.mean())

    lowered = [w.lower() for w in words]
    counts: dict[str, int] = {}
    for word in lowered:
        counts[word] = counts.get(word, 0) + 1

    windows = [
        lowered[start : start + TTR_WINDOW]
        for start in range(0, max(len(lowered) - TTR_WINDOW + 1, 1), TTR_WINDOW)
    ]
    ratios = [len(set(window)) / len(window) for window in windows if window]

    return {
        "words_per_sentence": float(words_per_sentence),
        "chars_per_word": float(lengths.mean()),
        "syllables_per_word": syllables_per_word,
        # Flesch Reading Ease: higher is easier. Kept on its published scale so
        # the coefficient can be read against a literature.
        "flesch_reading_ease": float(
            206.835 - 1.015 * words_per_sentence - 84.6 * syllables_per_word
        ),
        "long_word_rate": float((lengths >= LONG_WORD_CHARS).mean()),
        "type_token_ratio": float(np.mean(ratios)) if ratios else float("nan"),
        "hapax_rate": float(sum(1 for c in counts.values() if c == 1) / len(counts)),
        # Not readability, but the same kind of surface fact, and dialogue is
        # both easy to predict and unevenly distributed across genres.
        "quote_rate": float((text.count('"') + text.count("“")) / len(words)),
    }


def readability_names() -> list[str]:
    """The feature names, in a stable order."""
    return sorted(readability_features("A short sentence. Another one here now."))
