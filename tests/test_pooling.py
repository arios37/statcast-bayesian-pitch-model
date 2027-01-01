"""
Tests for the closed-form pooled model.

Each one compares the shortcut with something that doesn't use it: brute-force
integration, a limit with a known answer, or simulated leagues where the truth
is known.
"""

import numpy as np
import pytest
from scipy.stats import norm

from src.pooling import MU_PRIOR_SD, TAU_PRIOR_SD, fit_pooling, pitcher_posteriors

SIGMA = 0.2252


def test_matches_brute_force_integration():
    """Integrate mu, tau and alpha on a grid with no algebra."""
    n = np.array([200.0, 900.0, 2500.0])
    ybar = np.array([0.020, -0.012, 0.004])
    sigma = 0.2

    mu = np.linspace(-0.25, 0.25, 251)
    tau = np.linspace(2e-4, 0.15, 300)
    alpha = np.linspace(-0.4, 0.4, 1601)
    step = alpha[1] - alpha[0]
    lik = norm.pdf(ybar[:, None], alpha, sigma / np.sqrt(n)[:, None])  # pitcher x alpha

    joint = np.zeros((len(tau), len(mu)))
    first_moment = np.zeros_like(joint)
    for i, t in enumerate(tau):
        prior = norm.pdf(alpha[:, None], mu, t)
        prior /= prior.sum(axis=0) * step  # keep narrow priors normalized on the grid
        evidence = lik @ prior * step  # pitcher x mu
        joint[i] = (
            evidence.prod(axis=0)
            * norm.pdf(mu, 0, MU_PRIOR_SD)
            * norm.pdf(t, 0, TAU_PRIOR_SD)
        )
        first_moment[i] = ((lik[0] * alpha) @ prior * step) / evidence[0]
    joint /= joint.sum()

    fit = fit_pooling(n, ybar, sigma, tau_max=0.3)
    post = pitcher_posteriors(fit, n, ybar)
    assert fit.tau_mean == pytest.approx((joint.sum(axis=1) * tau).sum(), rel=0.01)
    assert fit.mu_mean == pytest.approx((joint.sum(axis=0) * mu).sum(), abs=2e-4)
    assert post["mean"][0] == pytest.approx((joint * first_moment).sum(), abs=3e-4)


def test_more_pitches_means_less_shrinkage():
    n = np.array([50, 500, 3000] + [1000] * 50)
    rng = np.random.default_rng(0)
    ybar = np.concatenate([[-0.02] * 3, rng.normal(0, 0.008, 50)])
    post = pitcher_posteriors(fit_pooling(n, ybar, SIGMA), n, ybar)
    assert post["mean"][2] < post["mean"][1] < post["mean"][0] < 0
    assert post["sd"][2] < post["sd"][1] < post["sd"][0]


def test_identical_pitchers_collapse_to_the_league_mean():
    n = np.full(400, 1000)
    ybar = np.full(400, 0.003)
    fit = fit_pooling(n, ybar, SIGMA)
    assert fit.tau_mean < 0.001
    assert fit.mu_mean == pytest.approx(0.003, abs=1e-4)


@pytest.mark.parametrize("skewed", [False, True])
def test_intervals_cover_the_truth(skewed):
    """
    90% intervals should hold the true value about 90% of the time.

    The skewed case draws pitches from a shifted gamma with the same standard
    deviation. Real run values are skewed like that, and the model assumes they
    are Normal. At pitcher level the averaging makes that harmless.
    """
    rng = np.random.default_rng(1)
    n = np.tile([100, 300, 600, 1200, 2500], 120)
    covered = []
    for _ in range(4):
        truth = rng.normal(0.0005, 0.006, len(n))
        if skewed:
            shape = 0.5  # skewness 2.8
            total = rng.gamma(shape * n)
            noise = (total / n - shape) * SIGMA / np.sqrt(shape)
        else:
            noise = rng.normal(0, SIGMA / np.sqrt(n))
        post = pitcher_posteriors(fit_pooling(n, truth + noise, SIGMA), n, truth + noise)
        covered.append(((post["lo"] < truth) & (truth < post["hi"])).mean())
    assert np.mean(covered) == pytest.approx(0.90, abs=0.02)


def test_p_better_matches_simulation():
    rng = np.random.default_rng(2)
    n = np.full(300, 800)
    ybar = rng.normal(0, np.sqrt(0.006**2 + SIGMA**2 / 800), 300)
    fit = fit_pooling(n, ybar, SIGMA)
    post = pitcher_posteriors(fit, n, ybar)
    draw = rng.choice(len(fit.tau), 200_000, p=fit.weight)
    tau, mu = fit.tau[draw], rng.normal(fit.mu_hat[draw], np.sqrt(fit.mu_var[draw]))
    w = tau**2 / (tau**2 + SIGMA**2 / 800)
    alpha = rng.normal(w * ybar[0] + (1 - w) * mu, np.sqrt(w * SIGMA**2 / 800))
    assert post["p_better"][0] == pytest.approx((alpha < mu).mean(), abs=0.005)
    assert post["lo"][0] == pytest.approx(np.quantile(alpha, 0.05), abs=1e-4)


def test_refuses_a_grid_that_cuts_off_the_posterior():
    with pytest.raises(ValueError, match="tau_max"):
        fit_pooling(np.full(50, 1000), np.linspace(-0.1, 0.1, 50), SIGMA, tau_max=0.02)
