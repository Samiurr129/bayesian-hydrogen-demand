"""Bayesian Poisson regression fitted with Metropolis-Hastings, from scratch.

Model
-----
events_i ~ Poisson(lambda_i)
log(lambda_i) = intercept + b_flow * z(log truck flow) + b_weekend * weekend
                + b_trend * (month - 3)

Priors (stated before fitting, weakly informative on the log scale)
--------------------------------------------------------------------
intercept  ~ Normal(2.0, 1.0)   # baseline near exp(2) = 7.4 events/day
each slope ~ Normal(0.0, 1.0)   # a slope of 1 already multiplies demand by e

PyMC was not available in the build environment (pip install was blocked by
the externally managed system Python), so the sampler is a plain random-walk
Metropolis-Hastings implementation using only NumPy. That suits study: every
step of the algorithm is visible and short.
"""
from __future__ import annotations

import numpy as np

PRIOR_MEAN = np.array([2.0, 0.0, 0.0, 0.0])
PRIOR_SD = np.array([1.0, 1.0, 1.0, 1.0])
# Tuned by trial runs so the acceptance rate lands near 0.3. Too large a step
# is almost always rejected; too small a step crawls and mixes slowly.
PROPOSAL_SD = np.array([0.012, 0.016, 0.014, 0.0063])


def log_prior(beta: np.ndarray) -> float:
    z = (beta - PRIOR_MEAN) / PRIOR_SD
    return float(-0.5 * np.sum(z**2) - np.sum(np.log(PRIOR_SD)))


def log_likelihood(beta: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    """Poisson log likelihood, dropping the constant -log(y!) term.

    The dropped term is the same for every beta, so it cancels in the
    Metropolis-Hastings accept/reject ratio.
    """
    eta = X @ beta
    if np.any(eta > 50):  # guard against overflow in exp
        return -np.inf
    return float(np.sum(y * eta - np.exp(eta)))


def log_posterior(beta: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    return log_prior(beta) + log_likelihood(beta, X, y)


def run_chain(
    X: np.ndarray,
    y: np.ndarray,
    n_iter: int = 8000,
    burn_in: int = 2000,
    seed: int = 42,
    start: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """One random-walk Metropolis-Hastings chain.

    Returns (kept draws after burn-in, acceptance rate over all iterations).
    Proposal is symmetric, so the Hastings correction term is 1 and the
    acceptance probability is min(1, posterior_new / posterior_old), computed
    on the log scale for numerical safety.
    """
    rng = np.random.default_rng(seed)
    beta = PRIOR_MEAN.copy() if start is None else start.astype(float).copy()
    current = log_posterior(beta, X, y)
    draws = np.empty((n_iter, len(beta)))
    accepted = 0
    for i in range(n_iter):
        proposal = beta + rng.normal(0.0, PROPOSAL_SD)
        proposed = log_posterior(proposal, X, y)
        log_alpha = proposed - current
        if np.log(rng.uniform()) < log_alpha:
            beta, current = proposal, proposed
            accepted += 1
        draws[i] = beta
    return draws[burn_in:], accepted / n_iter


def run_chains(
    X: np.ndarray, y: np.ndarray, n_chains: int = 4, n_iter: int = 8000,
    burn_in: int = 2000, seed: int = 42,
) -> tuple[np.ndarray, list[float]]:
    """Run several chains from dispersed starting points (needed for R-hat)."""
    rng = np.random.default_rng(seed)
    chains, rates = [], []
    for c in range(n_chains):
        start = PRIOR_MEAN + rng.normal(0.0, 0.4, size=len(PRIOR_MEAN))
        draws, rate = run_chain(X, y, n_iter, burn_in, seed=seed + 100 + c, start=start)
        chains.append(draws)
        rates.append(rate)
    return np.stack(chains), rates  # shape (chains, draws, params)
