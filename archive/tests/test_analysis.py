"""The confound report is what distinguishes a real association from one that
runs through a third variable. It is tested on data where the answer is known by
construction, because the defect it exists to catch produced four features that
passed correction on a length artifact alone.
"""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from novel_popularity.analysis import (
    component_structure,
    confound_report,
    partial_effect,
    within_group_effect,
)


def make_frame(n: int = 800, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    length = rng.normal(size=n)
    return pd.DataFrame(
        {
            "n_tokens": length,
            "log_ratings_count": length + rng.normal(scale=0.5, size=n),
            # Driven entirely by length: its association must vanish.
            "spurious": length + rng.normal(scale=0.3, size=n),
            # Independent of length, genuinely related to the outcome.
            "genuine": rng.normal(size=n),
            "noise": rng.normal(size=n),
        }
    )


def test_an_association_running_through_the_confound_collapses() -> None:
    frame = make_frame()
    row = confound_report(frame, features=["spurious"]).iloc[0]
    assert abs(row["rho_with_confound"]) > 0.9
    assert abs(row["rho_raw"]) > 0.5
    assert abs(row["rho_partial"]) < 0.1
    assert row["shrinkage"] > 0.4


def test_an_association_independent_of_the_confound_survives() -> None:
    frame = make_frame()
    frame["log_ratings_count"] = frame["log_ratings_count"] + 2 * frame["genuine"]
    row = confound_report(frame, features=["genuine"]).iloc[0]
    assert abs(row["rho_with_confound"]) < 0.1
    assert abs(row["rho_partial"]) > 0.5
    assert abs(row["shrinkage"]) < 0.1


def test_features_are_ordered_by_how_much_they_shrink() -> None:
    frame = make_frame()
    report = confound_report(frame, features=["spurious", "genuine", "noise"])
    assert report.iloc[0]["feature"] == "spurious"


def test_the_confound_is_not_reported_against_itself() -> None:
    frame = make_frame()
    report = confound_report(frame, features=["n_tokens", "genuine"])
    assert "n_tokens" not in set(report["feature"])


class TestPartialEffectStandardErrors:
    """Residual variance in this sample runs with a book's rating count, so the
    classical estimator aims at the wrong variance. These tests fix the
    behaviour that matters: what the reported p-value does under that violation.
    """

    @staticmethod
    def heteroskedastic_frame(seed: int, n: int = 400) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        feature = rng.normal(size=n)
        control = rng.normal(size=n)
        # The noisy observations are exactly the high-leverage ones. That is the
        # arrangement the classical estimator misreads, and it is the shape the
        # real data has: spread is widest at the extremes of the outcome.
        error = rng.normal(scale=0.2 + 2.0 * np.abs(feature), size=n)
        return pd.DataFrame(
            {
                "feature": feature,
                "n_tokens": control,
                "log_ratings_count": 0.5 * control + error,
            }
        )

    def test_a_null_feature_is_not_declared_significant_at_five_times_the_rate(self) -> None:
        # With classical errors this design rejects a true null about 24% of the
        # time at alpha 0.05. The correction exists to bring that back down.
        rejections = sum(
            partial_effect(self.heteroskedastic_frame(seed), "feature")["p"] < 0.05
            for seed in range(200)
        )
        assert rejections / 200 < 0.12

    def test_a_real_effect_is_still_found(self) -> None:
        # A conservative variance estimate is only useful if it keeps the power
        # to see an effect that is there.
        frame = self.heteroskedastic_frame(seed=0)
        frame["log_ratings_count"] = frame["log_ratings_count"] + 2.0 * frame["feature"]
        result = partial_effect(frame, "feature")
        assert result["p"] < 0.001
        assert result["coefficient"] > 1.5

    def test_the_coefficient_is_the_ordinary_least_squares_one(self) -> None:
        # HC3 changes the variance estimate, never the point estimate. A change
        # here would mean the fit itself had been altered.
        frame = self.heteroskedastic_frame(seed=1)
        data = frame.dropna()
        standardised = (data["feature"] - data["feature"].mean()) / data["feature"].std()
        design = sm.add_constant(
            pd.DataFrame({"feature": standardised, "n_tokens": data["n_tokens"]})
        )
        plain = sm.OLS(data["log_ratings_count"], design).fit()
        assert partial_effect(frame, "feature")["coefficient"] == pytest.approx(
            plain.params["feature"]
        )


class TestWithinGroupEffect:
    """Separating an association that holds inside a group from one that only
    holds between groups. Both look identical in a pooled regression, and the
    difference is what explains why these features survive controls but not a
    split that holds authors out.
    """

    @staticmethod
    def frame(between: float, within: float, n_groups: int = 200, seed: int = 0) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        group = np.repeat(np.arange(n_groups), 3)
        n = group.shape[0]
        group_level = rng.normal(size=n_groups)[group]
        deviation = rng.normal(size=n)
        return pd.DataFrame(
            {
                "author_id": group,
                "n_tokens": rng.normal(size=n),
                "feature": group_level + deviation,
                "log_ratings_count": between * group_level
                + within * deviation
                + rng.normal(scale=0.3, size=n),
            }
        )

    def test_an_effect_that_only_holds_between_groups_disappears(self) -> None:
        frame = self.frame(between=1.5, within=0.0)
        assert partial_effect(frame, "feature")["p"] < 1e-6, "pooled sees it"
        assert within_group_effect(frame, "feature")["p"] > 0.05, "within must not"

    def test_an_effect_that_holds_inside_groups_survives(self) -> None:
        result = within_group_effect(self.frame(between=0.0, within=1.5), "feature")
        assert result["p"] < 1e-6
        assert result["coefficient"] > 0

    def test_single_book_authors_are_dropped_and_counted(self) -> None:
        frame = self.frame(between=0.0, within=1.5, n_groups=50)
        singles = frame.drop_duplicates("author_id").assign(
            author_id=lambda f: f["author_id"] + 1000
        )
        result = within_group_effect(pd.concat([frame, singles]), "feature")
        assert result["n_books"] == len(frame), "the added singletons carry no within variation"
        assert result["n_groups"] == 50

    def test_a_feature_constant_within_every_group_is_not_identified(self) -> None:
        # Series membership behaves this way: no within variation, so a fit
        # would return an arbitrary coefficient rather than nothing.
        frame = self.frame(between=1.5, within=0.0)
        frame["feature"] = frame["author_id"].astype(float)
        assert np.isnan(within_group_effect(frame, "feature")["coefficient"])


class TestComponentStructure:
    """Correlated features reported one by one overstate what was found. These
    fix the two things the rotation has to get right: that a block of features
    driven by one latent quantity collapses to one component, and that a
    component is not judged by how much feature variance it holds — on the real
    data the strongest association sits in the fourth one.
    """

    @staticmethod
    def frame(n_groups: int = 300, seed: int = 0) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        group = np.repeat(np.arange(n_groups), 3)
        n = group.shape[0]
        # A loud latent quantity that says nothing about the outcome, and a quiet
        # one that says everything. Variance order and relevance disagree.
        loud = rng.normal(scale=3.0, size=n)
        quiet = rng.normal(scale=0.3, size=n)
        columns = {f"loud_{i}": loud + rng.normal(scale=0.3, size=n) for i in range(6)}
        columns.update({f"quiet_{i}": quiet + rng.normal(scale=0.05, size=n) for i in range(2)})
        return pd.DataFrame(
            {
                "author_id": group,
                "n_tokens": rng.normal(size=n),
                **columns,
                "log_ratings_count": 3.0 * quiet + rng.normal(scale=0.5, size=n),
            }
        )

    @property
    def features(self) -> list[str]:
        return [f"loud_{i}" for i in range(6)] + [f"quiet_{i}" for i in range(2)]

    def test_features_driven_by_one_quantity_collapse_into_one_component(self) -> None:
        report = component_structure(self.frame(), self.features)
        assert report.iloc[0]["variance_share"] > 0.5

    def test_the_component_that_matters_is_not_the_largest(self) -> None:
        # The point of reporting every component rather than the top few.
        report = component_structure(self.frame(), self.features)
        best = report.loc[report["correlation"].abs().idxmax()]
        assert best["component"] > 1
        assert best["p"] < 1e-6

    def test_the_loudest_component_is_named_by_its_own_features(self) -> None:
        report = component_structure(self.frame(), self.features)
        assert "loud" in report.iloc[0]["top_loadings"]

    def test_a_feature_with_no_within_group_variation_is_refused(self) -> None:
        frame = self.frame()
        frame["loud_0"] = frame["author_id"].astype(float)
        with pytest.raises(ValueError, match="no variation left"):
            component_structure(frame, self.features)
