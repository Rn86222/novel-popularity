"""Relate surprisal features to Goodreads popularity.

Roughly forty features are tested against each outcome, so uncorrected p-values
would produce apparent findings by construction: at alpha 0.05, two "significant"
features are the *expected* result under a true null. Every function here
therefore reports Benjamini-Hochberg q-values alongside p, and the q column is
the one to read.

Nothing here is confirmatory. Until a primary family is fixed before the data it
will be tested on (see "next to decide" in docs/RESEARCH.md), these results are
exploratory and should be described as such.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

from novel_popularity.features import ORDER_INVARIANT, feature_names
from novel_popularity.prediction import DEFAULT_CONTROLS

logger = logging.getLogger(__name__)



PRIMARY_FEATURES: tuple[str, ...] = (
    "dfa_alpha_excess",
    "dfa_crossover_excess",
    "wavelet_scale_entropy_excess",
    "cwt_mix_dispersion_excess",
    "mean",
)
"""One operationalisation of the hypothesis, not the hypothesis.

The hypothesis in docs/RESEARCH.md is that popularity relates to the temporal
structure of surprisal. "Temporal structure" admits several measurements, and
these four narrow it to one: organisation across timescales — the reach of
correlation, whether it changes with scale, how variance is spread over scales,
and how far the scale mix strays from its own average, each against the book's
own shuffled baseline.

The fourth was called ``cwt_nonstationarity`` and described as the mix drifting
*through* the book. It never measured that — it is unchanged by permuting the
positions — so it carries its accurate name here. The quantity under test is the
same one as before; only the label is corrected, which leaves the family fixed.

``mean`` is the rival explanation: a plain difference in average surprisal,
which is what the first pilot found.

Two things follow, and both are easy to forget when reading the output. None of
these features surviving does not refute the hypothesis — it refutes this
narrowing. And the contour features, which measure temporal structure just as
much and are the ones that did survive controls, are not in here; the reason
they were left out is not recorded anywhere.

**This is not a pre-registered set.** It was chosen after seeing pilot results,
so it reduces the multiple-comparison burden without conferring confirmatory
status — the exploratory sweep it is held apart from is no weaker in principle.
Choosing the family for a confirmatory test has to happen before the next corpus
is scored, not after.
"""


def available_features(frame: pd.DataFrame) -> list[str]:
    """Every surprisal feature column present in ``frame``, in a stable order."""
    return [name for name in feature_names() if name in frame.columns]


def exploratory_features(frame: pd.DataFrame) -> list[str]:
    """Features for the exploratory sweep: distributional plus baseline-corrected.

    Raw order-dependent features are dropped in favour of their ``*_excess``
    counterparts. Keeping both would test the same quantity twice — once with
    the chance level left in and once with it removed — and spend FDR budget on
    the duplicate.
    """
    return [
        name
        for name in available_features(frame)
        if name in ORDER_INVARIANT or name.endswith("_excess")
    ]


def correlate_with_popularity(
    frame: pd.DataFrame,
    outcome: str = "log_ratings_count",
    *,
    features: list[str] | None = None,
) -> pd.DataFrame:
    """Rank-correlate every feature with the outcome, FDR-corrected.

    Spearman rather than Pearson: popularity is heavy-tailed even after the log
    transform, and several features are bounded, so a monotone association is
    the most that can honestly be claimed.
    """
    columns = features if features is not None else exploratory_features(frame)
    rows = []
    for column in columns:
        pair = frame[[column, outcome]].dropna()
        if len(pair) < 3 or pair[column].nunique() < 2:
            continue
        rho, p = stats.spearmanr(pair[column], pair[outcome])
        rows.append({"feature": column, "n": len(pair), "spearman_rho": rho, "p": p})

    results = pd.DataFrame(rows)
    if results.empty:
        return results
    results["q"] = multipletests(results["p"], method="fdr_bh")[1]
    return results.sort_values("p").reset_index(drop=True)


def partial_effect(
    frame: pd.DataFrame,
    feature: str,
    outcome: str = "log_ratings_count",
    controls: tuple[str, ...] = DEFAULT_CONTROLS,
) -> dict[str, float]:
    """OLS of ``outcome`` on one standardised feature plus controls.

    Standardising the feature makes the coefficient read as "change in the
    outcome per standard deviation of the feature", which is comparable across
    features on wildly different scales.

    Standard errors are HC3. Residual variance is not constant across this
    sample — it varies by a factor of five with how many ratings a book has
    (Breusch-Pagan p = 2e-96) — so the classical estimator converges to the
    wrong variance rather than merely a noisy one, and the p-value is then read
    off a distribution the statistic does not follow. HC3 leaves the coefficient
    untouched and only corrects that. On the measured data it moves standard
    errors by 3.5% at the median and 20% at the worst, and changes no verdict.
    """
    usable = [c for c in controls if c in frame.columns]
    data = frame[[feature, outcome, *usable]].dropna()
    if len(data) <= len(usable) + 2:
        return {"coefficient": float("nan"), "p": float("nan"), "n": float(len(data))}

    predictors = data[[feature, *usable]].astype(float)
    spread = float(predictors[feature].std())
    if not spread > 0:
        # A constant predictor is not identified. Standardising it to zeros and
        # fitting anyway yields an arbitrary coefficient with a p-value that
        # looks real — exactly how a degenerate feature reached the results table.
        return {"coefficient": float("nan"), "p": float("nan"), "n": float(len(data))}

    predictors[feature] = (predictors[feature] - predictors[feature].mean()) / spread
    model = sm.OLS(data[outcome].astype(float), sm.add_constant(predictors)).fit(cov_type="HC3")

    return {
        "coefficient": float(model.params[feature]),
        "p": float(model.pvalues[feature]),
        "n": float(len(data)),
        "r_squared": float(model.rsquared),
    }


def partial_effects(
    frame: pd.DataFrame,
    outcome: str = "log_ratings_count",
    controls: tuple[str, ...] = DEFAULT_CONTROLS,
    *,
    features: list[str] | None = None,
) -> pd.DataFrame:
    """Run :func:`partial_effect` for every feature, FDR-corrected."""
    columns = features if features is not None else exploratory_features(frame)
    # A feature used as its own control would be regressed on itself.
    rows = [
        {"feature": column, **partial_effect(frame, column, outcome, controls)}
        for column in columns
        if column not in controls
    ]
    results = pd.DataFrame(rows).dropna(subset=["p"])
    if results.empty:
        return results
    results["q"] = multipletests(results["p"], method="fdr_bh")[1]
    return results.sort_values("p").reset_index(drop=True)


def test_primary_hypothesis(
    frame: pd.DataFrame,
    outcome: str = "log_ratings_count",
    controls: tuple[str, ...] = DEFAULT_CONTROLS,
) -> pd.DataFrame:
    """Test only :data:`PRIMARY_FEATURES`, corrected within that small family.

    Held apart from the exploratory sweep because a five-way correction and a
    fifty-way correction are not the same test, and reporting a feature under
    whichever of the two flatters it is how exploratory work turns into a false
    finding.
    """
    rows = []
    for feature in PRIMARY_FEATURES:
        if feature not in frame.columns:
            logger.warning("primary feature %s is missing from the table", feature)
            continue
        pair = frame[[feature, outcome]].dropna()
        rho, p = (
            stats.spearmanr(pair[feature], pair[outcome]) if len(pair) >= 3 else (float("nan"),) * 2
        )
        rows.append(
            {
                "feature": feature,
                "spearman_rho": rho,
                "p_raw": p,
                **{
                    f"controlled_{k}": v
                    for k, v in partial_effect(frame, feature, outcome, controls).items()
                },
            }
        )

    results = pd.DataFrame(rows)
    if results.empty:
        return results
    usable = results["p_raw"].notna()
    results.loc[usable, "p_bonferroni"] = multipletests(
        results.loc[usable, "p_raw"], method="bonferroni"
    )[1]
    return results


def confound_report(
    frame: pd.DataFrame,
    confound: str = "n_tokens",
    outcome: str = "log_ratings_count",
    *,
    features: list[str] | None = None,
) -> pd.DataFrame:
    """How much of each feature's association with the outcome runs through
    ``confound``.

    Reported alongside the results rather than kept as a separate check, because
    running it separately is how a defect got a hearing: the multiscale features
    correlated with book length at up to 0.57, length correlates with popularity,
    and four of them passed Bonferroni on that basis alone. The columns to read
    together are ``rho_with_confound`` and the change from ``rho_raw`` to
    ``rho_partial`` — a feature that loses its association once the confound is
    partialled out was measuring the confound.

    Partialling is done on ranks, so it matches the Spearman correlations
    reported elsewhere and does not assume the relationships are linear.
    """
    columns = features if features is not None else exploratory_features(frame)
    rows = []
    for column in columns:
        if column == confound:
            continue
        data = frame[[column, outcome, confound]].dropna()
        if len(data) < 10 or data[column].nunique() < 2:
            continue
        ranks = data.rank()
        residual = {
            name: sm.OLS(ranks[name], sm.add_constant(ranks[[confound]])).fit().resid
            for name in (column, outcome)
        }
        rows.append(
            {
                "feature": column,
                "rho_with_confound": stats.spearmanr(data[column], data[confound])[0],
                "rho_raw": stats.spearmanr(data[column], data[outcome])[0],
                "rho_partial": stats.pearsonr(residual[column], residual[outcome])[0],
            }
        )

    results = pd.DataFrame(rows)
    if results.empty:
        return results
    results["shrinkage"] = results["rho_raw"].abs() - results["rho_partial"].abs()
    return results.reindex(results["shrinkage"].abs().sort_values(ascending=False).index)


def popularity_groups(
    frame: pd.DataFrame, outcome: str = "log_ratings_count", n_groups: int = 3
) -> pd.Series:
    """Label rows by popularity quantile.

    Grouping is for plotting only. The regressions above keep popularity
    continuous, so no result depends on where these boundaries fall.
    """
    labels = [f"q{i + 1}" for i in range(n_groups)]
    return pd.qcut(frame[outcome], q=n_groups, labels=labels)


def describe_outcome(frame: pd.DataFrame) -> pd.DataFrame:
    """Spread of the popularity measures, to check the sample is not degenerate.

    A pilot drawn entirely from famous books has almost no variance in
    ``ratings_count``, and no amount of modelling recovers a relationship the
    sample cannot express.
    """
    columns = [
        c
        for c in ("ratings_count", "log_ratings_count", "average_rating", "text_reviews_count")
        if c in frame.columns
    ]
    return frame[columns].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9])


def within_group_effect(
    frame: pd.DataFrame,
    feature: str,
    outcome: str = "log_ratings_count",
    controls: tuple[str, ...] = DEFAULT_CONTROLS,
    *,
    group_column: str = "author_id",
) -> dict[str, float]:
    """The same regression, run inside groups rather than across them.

    Every column is centred within its group before fitting, so the estimate
    rests only on how books by the *same* author differ. That removes author
    standing, era and house style together, which no list of controls does as
    completely — ``log_author_ratings_count`` adjusts for how known an author is,
    not for who they are.

    It answers a specific question left by the predictive comparison: the
    correlations survive controls, but nothing survives a split that holds
    authors out, and "the effect lives between authors rather than within them"
    would explain both. Standard errors are clustered by group, since books by
    one author are not independent draws.

    Authors with a single book contribute no within variation and are dropped;
    the returned ``n_books`` and ``n_groups`` say how much of the sample is left.
    """
    usable = [c for c in controls if c in frame.columns and c != feature]
    columns = [feature, outcome, *usable, group_column]
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise KeyError(f"frame is missing {missing}")

    data = frame[columns].dropna()
    counts = data[group_column].value_counts()
    data = data[data[group_column].isin(counts[counts >= 2].index)]
    if data.empty or data[group_column].nunique() < 2:
        return {
            "coefficient": float("nan"),
            "p": float("nan"),
            "n_books": float(len(data)),
            "n_groups": 0.0,
        }

    numeric = [feature, outcome, *usable]
    centred = data[numeric].astype(float) - data.groupby(group_column)[numeric].transform("mean")
    spread = float(centred[feature].std())
    if not spread > 0:
        # Constant within every group: the within estimator is not identified,
        # and fitting anyway returns an arbitrary coefficient with a p-value.
        return {
            "coefficient": float("nan"),
            "p": float("nan"),
            "n_books": float(len(data)),
            "n_groups": float(data[group_column].nunique()),
        }
    centred[feature] = centred[feature] / spread

    model = sm.OLS(centred[outcome], sm.add_constant(centred[[feature, *usable]])).fit(
        cov_type="cluster", cov_kwds={"groups": data[group_column].to_numpy()}
    )
    return {
        "coefficient": float(model.params[feature]),
        "p": float(model.pvalues[feature]),
        "n_books": float(len(data)),
        "n_groups": float(data[group_column].nunique()),
    }


def component_structure(
    frame: pd.DataFrame,
    features: list[str],
    outcome: str = "log_ratings_count",
    controls: tuple[str, ...] = DEFAULT_CONTROLS,
    *,
    group_column: str = "author_id",
    n_components: int = 8,
) -> pd.DataFrame:
    """How many separate things a set of features measures, and which relate to
    the outcome.

    Reporting twenty-four correlated features as twenty-four results overstates
    what was found; the surprisal features overlap heavily by construction, since
    several of them are different summaries of the same spectrum. This rotates
    them to orthogonal components and reports each component's association.

    Components are ordered by variance, which is *not* the order that matters:
    on this corpus the fourth component holds five percent of the feature
    variance and the strongest association of any of them. Ranking by variance
    and keeping the top few would have discarded it.

    Everything is residualised on ``controls`` and centred within ``group_column``
    first, so the structure is of the variation that actually enters the estimate.
    """
    columns = [*features, outcome, *[c for c in controls if c in frame.columns]]
    data = frame[[*columns, group_column]].dropna()
    counts = data[group_column].value_counts()
    data = data[data[group_column].isin(counts[counts >= 2].index)]
    if len(data) <= len(columns):
        raise ValueError(f"{len(data)} usable books cannot support {len(columns)} columns")

    usable = [c for c in controls if c in frame.columns]
    within = data[columns].astype(float) - data.groupby(group_column)[columns].transform("mean")
    design = sm.add_constant(within[usable]) if usable else None
    residual = pd.DataFrame(
        {
            name: (sm.OLS(within[name], design).fit().resid if design is not None else within[name])
            for name in [*features, outcome]
        }
    )

    block = residual[features]
    spread = block.std()
    if (spread <= 0).any():
        raise ValueError(f"no variation left in {list(spread[spread <= 0].index)}")
    standardised = (block - block.mean()) / spread

    eigenvalues, eigenvectors = np.linalg.eigh(np.corrcoef(standardised.to_numpy().T))
    order = np.argsort(-eigenvalues)
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    scores = standardised.to_numpy() @ eigenvectors
    target = residual[outcome].to_numpy()

    rows = []
    for index in range(min(n_components, scores.shape[1])):
        correlation, p_value = stats.pearsonr(scores[:, index], target)
        loadings = sorted(
            zip(features, eigenvectors[:, index], strict=True), key=lambda pair: -abs(pair[1])
        )
        rows.append(
            {
                "component": index + 1,
                "variance_share": float(eigenvalues[index] / eigenvalues.sum()),
                "correlation": float(correlation),
                "p": float(p_value),
                "top_loadings": ", ".join(f"{name} {value:+.2f}" for name, value in loadings[:4]),
                "n_books": len(residual),
            }
        )
    return pd.DataFrame(rows)


def binned_shape(
    frame: pd.DataFrame,
    feature: str,
    outcome: str = "log_ratings_count",
    controls: tuple[str, ...] = DEFAULT_CONTROLS,
    *,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Mean outcome per bin of one feature, both taken net of ``controls``.

    A ridge or OLS fit assigns each feature a single coefficient, so it can only
    express "more of this, more of that". If the true relation rises and then
    falls, the fitted slope is an average of the two halves and lands near zero
    — indistinguishable in the output from no relation at all. Binning shows the
    shape before any functional form is imposed on it.

    Both sides are residualised on the controls first (Frisch-Waugh), so the
    axes are the feature and the outcome with length, era and author standing
    already removed. Binning the raw feature instead would show a curve that
    those three produce.
    """
    usable = [c for c in controls if c in frame.columns and c != feature]
    data = frame[[feature, outcome, *usable]].dropna().astype(float)
    if len(data) <= len(usable) + n_bins:
        raise ValueError(f"{len(data)} usable rows is too few for {n_bins} bins of {feature}")

    design = sm.add_constant(data[usable]) if usable else pd.DataFrame({"const": 1.0}, data.index)
    feature_residual = sm.OLS(data[feature], design).fit().resid
    outcome_residual = sm.OLS(data[outcome], design).fit().resid

    # Ranked bins, not equal-width: equal-width bins on a skewed feature put
    # almost every book in one bin and a handful in the tails, and the tail
    # means then swing on two or three books.
    bins = pd.qcut(feature_residual.rank(method="first"), n_bins, labels=False)
    grouped = pd.DataFrame(
        {"bin": bins, "feature": feature_residual, "outcome": outcome_residual}
    ).groupby("bin")

    result = grouped.agg(
        feature_mean=("feature", "mean"),
        outcome_mean=("outcome", "mean"),
        outcome_se=("outcome", lambda s: float(s.std(ddof=1) / np.sqrt(len(s)))),
        n=("outcome", "size"),
    ).reset_index()
    result.insert(0, "feature_name", feature)
    return result


def curvature_test(
    frame: pd.DataFrame,
    feature: str,
    outcome: str = "log_ratings_count",
    controls: tuple[str, ...] = DEFAULT_CONTROLS,
) -> dict[str, float]:
    """Fit outcome on the feature, its square and the controls; report the square.

    Turns the picture from :func:`binned_shape` into a number. A quadratic is
    the smallest departure from a straight line that can express "middling is
    best", which is the shape the reading-continuation account of interest
    predicts; a significant square means the linear model was mis-specified,
    not merely imprecise.

    The feature is standardised so the two terms are on a comparable scale, and
    standard errors are HC3 for the same reason as in :func:`partial_effect`.
    """
    usable = [c for c in controls if c in frame.columns and c != feature]
    data = frame[[feature, outcome, *usable]].dropna().astype(float)
    if len(data) <= len(usable) + 3:
        return {
            "linear": float("nan"),
            "quadratic": float("nan"),
            "p_quadratic": float("nan"),
            "n": float(len(data)),
        }

    spread = float(data[feature].std())
    if not spread > 0:
        return {
            "linear": float("nan"),
            "quadratic": float("nan"),
            "p_quadratic": float("nan"),
            "n": float(len(data)),
        }

    centred = (data[feature] - data[feature].mean()) / spread
    predictors = pd.DataFrame({feature: centred, f"{feature}_squared": centred**2}, data.index)
    for column in usable:
        predictors[column] = data[column]

    model = sm.OLS(data[outcome], sm.add_constant(predictors)).fit(cov_type="HC3")
    return {
        "linear": float(model.params[feature]),
        "quadratic": float(model.params[f"{feature}_squared"]),
        "p_quadratic": float(model.pvalues[f"{feature}_squared"]),
        "n": float(len(data)),
    }


def effect_by_ratings_floor(
    frame: pd.DataFrame,
    feature: str,
    outcome: str = "log_ratings_count",
    controls: tuple[str, ...] = DEFAULT_CONTROLS,
    *,
    floors: tuple[int, ...] = (0, 1, 2, 5, 10, 20, 30, 50, 100, 200, 500),
) -> pd.DataFrame:
    """Re-estimate one feature's effect over rising minimums on ``ratings_count``.

    Books with one or two ratings sit at the bottom of ``log1p(ratings_count)``
    whether nobody wanted to read them or nobody has entered them into
    Goodreads, and those are different facts about a book. The distinction is
    unresolvable from this data, but its consequences are not: if an effect only
    exists while those books are included, it is about catalogue presence rather
    than about readership, and raising the floor removes it.

    The floor is not a nuisance parameter to be chosen. Reporting the whole
    sweep is the point, because a coefficient that decays as the floor rises and
    one that holds mean opposite things.
    """
    rows = []
    for floor in floors:
        eligible = frame[frame["ratings_count"] >= floor]
        estimate = partial_effect(eligible, feature, outcome, controls)
        rows.append({"floor": floor, "feature": feature, **estimate})
    return pd.DataFrame(rows)
