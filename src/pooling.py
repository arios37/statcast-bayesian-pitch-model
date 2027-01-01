"""
Full-season partial pooling for pitcher run values.

The model, for pitcher j with n_j pitches and mean run value ybar_j:

    ybar_j  ~ Normal(alpha_j, sigma^2 / n_j)
    alpha_j ~ Normal(mu, tau^2)
    mu      ~ Normal(0, 0.1^2)
    tau     ~ HalfNormal(0.05)

With a Normal likelihood and no covariates, a pitcher's pitch count and mean
carry all the information, so the whole season fits without MCMC. mu and alpha
integrate out in closed form. tau does not, so it goes on a grid and every
result is averaged over it. "League mean" here is the average pitcher, with
everyone counted once, not the average pitch.

The priors on mu and tau match src/model.py. sigma is the pitch-level standard
deviation, treated as known and the same for everyone. 700K pitches pin it down
far more tightly than anything else here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import ndtr

MU_PRIOR_SD = 0.1
TAU_PRIOR_SD = 0.05


@dataclass(frozen=True)
class PooledFit:
    """Posterior for the league mean and the spread between pitchers."""

    tau: np.ndarray  # grid
    weight: np.ndarray  # posterior weight of each grid point
    mu_hat: np.ndarray  # E[mu | tau, data]
    mu_var: np.ndarray  # Var[mu | tau, data]
    sigma: float

    @property
    def tau_mean(self) -> float:
        return float(self.weight @ self.tau)

    @property
    def mu_mean(self) -> float:
        return float(self.weight @ self.mu_hat)

    def tau_interval(self, prob: float = 0.94) -> tuple[float, float]:
        cdf = np.cumsum(self.weight)
        tail = (1 - prob) / 2
        lo, hi = np.interp([tail, 1 - tail], cdf, self.tau)
        return float(lo), float(hi)


def fit_pooling(
    n: np.ndarray,
    ybar: np.ndarray,
    sigma: float,
    tau_max: float = 0.05,
    grid: int = 2000,
) -> PooledFit:
    """Posterior of (mu, tau) from each pitcher's pitch count and mean."""
    n = np.asarray(n, dtype=float)
    ybar = np.asarray(ybar, dtype=float)
    tau = np.linspace(tau_max / grid, tau_max, grid)

    var = sigma**2 / n + tau[:, None] ** 2  # Var[ybar_j | mu, tau]
    precision = (1 / var).sum(axis=1) + 1 / MU_PRIOR_SD**2
    mu_hat = (ybar / var).sum(axis=1) / precision

    log_post = (
        -0.5 * np.log(var).sum(axis=1)
        - 0.5 * np.log(precision)
        - 0.5 * ((ybar**2 / var).sum(axis=1) - precision * mu_hat**2)
        - 0.5 * (tau / TAU_PRIOR_SD) ** 2
    )
    weight = np.exp(log_post - log_post.max())
    weight /= weight.sum()
    if weight[-1] > 1e-6:
        raise ValueError(f"tau_max={tau_max} cuts off the posterior. Raise it.")
    return PooledFit(tau, weight, mu_hat, 1 / precision, sigma)


def pitcher_posteriors(
    fit: PooledFit,
    n: np.ndarray,
    ybar: np.ndarray,
    prob: float = 0.90,
) -> pd.DataFrame:
    """
    Posterior for each pitcher's true run value per pitch.

    Returns mean, sd, lo and hi (central interval), and p_better: the
    probability that the pitcher is better than the league mean. Lower run
    value is better for a pitcher.
    """
    n = np.asarray(n, dtype=float)
    ybar = np.asarray(ybar, dtype=float)
    noise = fit.sigma**2 / n
    tau2 = fit.tau[:, None] ** 2
    w = tau2 / (tau2 + noise)  # weight on the pitcher's own mean
    mu_hat, mu_var = fit.mu_hat[:, None], fit.mu_var[:, None]

    means = w * ybar + (1 - w) * mu_hat
    variances = w * noise + (1 - w) ** 2 * mu_var
    mean = fit.weight @ means
    sd = np.sqrt(fit.weight @ (variances + means**2) - mean**2)

    gap_sd = np.sqrt(w * noise + w**2 * mu_var)
    p_better = fit.weight @ ndtr(-w * (ybar - mu_hat) / gap_sd)

    def quantile(q: float) -> np.ndarray:
        """Invert the mixture CDF by bisection."""
        lo, hi = mean - 8 * sd, mean + 8 * sd
        for _ in range(50):
            mid = (lo + hi) / 2
            below = fit.weight @ ndtr((mid - means) / np.sqrt(variances)) < q
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        return (lo + hi) / 2

    tail = (1 - prob) / 2
    return pd.DataFrame({
        "mean": mean,
        "sd": sd,
        "lo": quantile(tail),
        "hi": quantile(1 - tail),
        "p_better": p_better,
    })
