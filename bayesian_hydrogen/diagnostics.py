"""MCMC diagnostics: R-hat, effective sample size and autocorrelation.

Written from scratch in NumPy so each definition can be read and checked.
"""
from __future__ import annotations

import numpy as np


def r_hat(chains: np.ndarray) -> np.ndarray:
    """Classic Gelman-Rubin R-hat per parameter. chains: (m chains, n draws, p).

    R-hat compares between-chain variance with within-chain variance.
    Values very close to 1.00 mean the chains agree with each other.
    """
    m, n, _ = chains.shape
    chain_means = chains.mean(axis=1)
    within = chains.var(axis=1, ddof=1).mean(axis=0)          # W
    between = n * chain_means.var(axis=0, ddof=1)             # B
    var_hat = (1 - 1 / n) * within + between / n
    return np.sqrt(var_hat / within)


def autocorrelation(x: np.ndarray, max_lag: int = 100) -> np.ndarray:
    x = x - x.mean()
    denom = np.sum(x**2)
    if denom == 0:
        return np.zeros(max_lag + 1)
    return np.array([np.sum(x[: len(x) - lag] * x[lag:]) / denom if lag else 1.0
                     for lag in range(max_lag + 1)])


def effective_sample_size(chains: np.ndarray) -> np.ndarray:
    """ESS per parameter, averaged over chains.

    ESS = n / (1 + 2 * sum of autocorrelations), summing lags while the
    autocorrelation stays positive. It estimates how many independent draws
    the correlated MCMC draws are worth.
    """
    m, n, p = chains.shape
    ess = np.empty(p)
    for j in range(p):
        per_chain = []
        for c in range(m):
            rho = autocorrelation(chains[c, :, j], max_lag=200)
            total = 0.0
            for lag in range(1, len(rho)):
                if rho[lag] <= 0:
                    break
                total += rho[lag]
            per_chain.append(n / (1 + 2 * total))
        ess[j] = float(np.sum(per_chain))
    return ess


def summarise(chains: np.ndarray, names: list[str]) -> list[dict]:
    flat = chains.reshape(-1, chains.shape[2])
    rhat = r_hat(chains)
    ess = effective_sample_size(chains)
    rows = []
    for j, name in enumerate(names):
        col = flat[:, j]
        rows.append({
            "parameter": name,
            "posterior_mean": float(col.mean()),
            "posterior_sd": float(col.std(ddof=1)),
            "ci_2.5": float(np.percentile(col, 2.5)),
            "ci_97.5": float(np.percentile(col, 97.5)),
            "r_hat": float(rhat[j]),
            "ess": float(ess[j]),
        })
    return rows
