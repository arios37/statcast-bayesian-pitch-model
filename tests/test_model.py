"""
Tests for the Bayesian model module.

These test model construction and diagnostics extraction
on tiny synthetic data. We don't run full MCMC in CI
(too slow + needs PyMC compiled). Instead we verify the
model graph is built correctly.
"""

import arviz as az
import numpy as np
import pandas as pd
import pytest
from scipy.stats import halfnorm, norm

from src.features import create_pitcher_index
from src.model import build_model, get_pitcher_effects


@pytest.fixture
def model_ready_df():
    """
    Minimal dataframe that looks like output from build_model_matrix().

    Standardized continuous features, pitcher_idx, all required columns.
    """
    np.random.seed(42)
    n = 200
    n_pitchers = 5

    df = pd.DataFrame({
        "pitcher_idx": np.random.choice(range(n_pitchers), n),
        "release_speed": np.random.normal(0, 1, n),  # standardized
        "release_spin_rate": np.random.normal(0, 1, n),
        "pfx_x": np.random.normal(0, 1, n),
        "pfx_z": np.random.normal(0, 1, n),
        "plate_x": np.random.normal(0, 1, n),
        "plate_z": np.random.normal(0, 1, n),
        "count_leverage": np.random.normal(0, 1, n),
        "platoon_adv": np.random.choice([0, 1], n),
        "stuff_composite": np.random.normal(0, 1, n),
        "total_movement": np.random.normal(0, 1, n),
        "delta_run_exp": np.random.normal(0, 0.15, n),
    })
    df["pitcher"] = df["pitcher_idx"] + 100
    return df


class TestBuildModel:
    def test_model_compiles(self, model_ready_df):
        """Model should compile without errors."""
        model, idata = build_model(model_ready_df, sample=False)
        assert model is not None
        assert idata is None  # didn't sample

    def test_model_has_expected_variables(self, model_ready_df):
        """Check that the model graph contains the right random variables."""
        model, _ = build_model(model_ready_df, sample=False)

        # Free RVs (things we're estimating)
        rv_names = {rv.name for rv in model.free_RVs}
        expected = {
            "mu_alpha", "sigma_alpha", "alpha_pitcher_offset",
            "beta_velo", "beta_hmov", "beta_vmov",
            "beta_loc_x", "beta_loc_z",
            "beta_count", "beta_platoon",
            "sigma",
        }
        for name in expected:
            assert name in rv_names, f"Missing RV: {name}"

    def test_model_has_observed(self, model_ready_df):
        """Model should have an observed variable for the likelihood."""
        model, _ = build_model(model_ready_df, sample=False)
        obs_names = {rv.name for rv in model.observed_RVs}
        assert "y_obs" in obs_names

    def test_pitcher_dim_matches(self, model_ready_df):
        """Pitcher dimension should match number of unique pitchers."""
        model, _ = build_model(model_ready_df, sample=False)
        n_pitchers = model_ready_df["pitcher_idx"].nunique()
        assert len(model.coords["pitcher"]) == n_pitchers

    def test_optional_stuff_included(self, model_ready_df):
        """When stuff_composite is present, beta_stuff should be in model."""
        model, _ = build_model(model_ready_df, sample=False)
        rv_names = {rv.name for rv in model.free_RVs}
        assert "beta_stuff" in rv_names

    def test_optional_spin_included(self, model_ready_df):
        """When release_spin_rate is present, beta_spin should be in model."""
        model, _ = build_model(model_ready_df, sample=False)
        rv_names = {rv.name for rv in model.free_RVs}
        assert "beta_spin" in rv_names

    def test_no_stuff_when_missing(self, model_ready_df):
        """When stuff_composite is absent, beta_stuff should not be in model."""
        df = model_ready_df.drop(columns=["stuff_composite"])
        model, _ = build_model(df, sample=False)
        rv_names = {rv.name for rv in model.free_RVs}
        assert "beta_stuff" not in rv_names


def test_density_matches_the_model_written_out_by_hand(model_ready_df):
    """
    Compare the PyMC graph with the same model in scipy at a random point.

    Any wrong sign, missing term, wrong index or wrong prior changes the number.
    """
    df = model_ready_df
    rng = np.random.default_rng(3)
    model, _ = build_model(df, sample=False)
    columns = {
        "beta_velo": "release_speed", "beta_hmov": "pfx_x", "beta_vmov": "pfx_z",
        "beta_loc_x": "plate_x", "beta_loc_z": "plate_z", "beta_count": "count_leverage",
        "beta_platoon": "platoon_adv", "beta_stuff": "stuff_composite",
        "beta_spin": "release_spin_rate",
    }
    beta = {name: rng.normal(0, 0.05) for name in columns}
    offset = rng.normal(size=5)
    mu_alpha, sigma_alpha, sigma = 0.01, 0.03, 0.2
    point = {
        **beta, "mu_alpha": mu_alpha, "alpha_pitcher_offset": offset,
        "sigma_alpha_log__": np.log(sigma_alpha), "sigma_log__": np.log(sigma),
    }

    mu = mu_alpha + sigma_alpha * offset[df["pitcher_idx"]]
    mu = mu + sum(beta[name] * df[col].to_numpy() for name, col in columns.items())
    expected = (
        norm.logpdf(df["delta_run_exp"], mu, sigma).sum()
        + norm.logpdf(list(beta.values()), 0, 0.1).sum()
        + norm.logpdf(mu_alpha, 0, 0.1)
        + norm.logpdf(offset).sum()
        + halfnorm.logpdf(sigma_alpha, scale=0.05)
        + halfnorm.logpdf(sigma, scale=0.1)
    )
    assert model.compile_logp(jacobian=False)(point) == pytest.approx(expected, rel=1e-8)


class TestPitcherLabels:
    """Effects have to land on the right pitcher."""

    def test_coords_are_pitcher_ids(self, model_ready_df):
        df, _ = create_pitcher_index(model_ready_df)
        model, _ = build_model(df, sample=False)
        assert list(model.coords["pitcher"]) == sorted(df["pitcher"].unique())

    def test_effects_are_labeled_by_id_after_sorting(self):
        # Pitcher 300 is best and 100 is worst, so sorting reverses the order.
        draws = np.random.default_rng(0).normal([0.02, 0.0, -0.02], 0.001, (2, 200, 3))
        idata = az.from_dict(
            posterior={"alpha_pitcher": draws},
            coords={"pitcher": [100, 200, 300]},
            dims={"alpha_pitcher": ["pitcher"]},
        )
        effects = get_pitcher_effects(idata)
        assert list(effects.index) == [300, 200, 100]
        assert effects.loc[300, "mean"] == pytest.approx(-0.02, abs=0.001)

    def test_gap_in_index_is_refused(self, model_ready_df):
        df = model_ready_df[model_ready_df["pitcher_idx"] != 2]
        with pytest.raises(ValueError, match="gaps"):
            build_model(df, sample=False)
