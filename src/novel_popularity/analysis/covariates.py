"""Covariates shared by every prediction model (docs/research-plan.md)."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from novel_popularity.analysis.features import MEASURES

NO_GENRE = "none"

_BIRTH = re.compile(r"(\d{3,4})\??\s*-")


def birth_year(author: object) -> float:
    """The birth year in a Gutenberg author entry such as ``Dickens, Charles, 1812-1870``."""
    found = _BIRTH.search(str(author)) if isinstance(author, str) else None
    return float(found.group(1)) if found else float("nan")


def covariate_table(books: pd.DataFrame) -> pd.DataFrame:
    """Numeric covariates, one row per book in the order given.

    ``books`` has ``author``, ``n_chars``, ``genre`` and the ``<measure>_mean`` and
    ``<measure>_sd`` columns of :func:`~novel_popularity.analysis.features.level_and_spread`.
    """
    born = books["author"].map(birth_year).astype(np.float64)
    missing = born.isna()
    if missing.all():
        raise ValueError("no author entry gives a birth year")
    table = pd.DataFrame(index=books.index)
    for measure in [m for m in MEASURES if f"{m}_mean" in books.columns]:
        table[f"{measure}_mean"] = books[f"{measure}_mean"]
        table[f"{measure}_sd"] = books[f"{measure}_sd"]
    table["log_chars"] = np.log(books["n_chars"].astype(np.float64))
    table["birth_year"] = born.fillna(born.mean())
    table["birth_year_missing"] = missing.astype(np.float64)
    genres = books["genre"].fillna(NO_GENRE).astype(str)
    dummies = pd.get_dummies(genres, prefix="genre", dtype=np.float64)
    return pd.concat([table, dummies], axis=1)
