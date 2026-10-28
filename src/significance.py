"""Significance tests for the revision: p-values to sit beside the intervals.

Everything else in this project reports 95% intervals from a bootstrap over
recordings. Reviewers asked for significance tests as well, so this module adds
two kinds, both respecting that clips from one recording are not independent:

* :func:`cluster_robust_ols` — least squares with CR1 cluster-robust standard
  errors and t-tests on G − 1 degrees of freedom (G = number of recordings).
  Used for every "cost per point" estimate.
* :func:`bootstrap_p` — a two-sided p-value read off the same recording-level
  bootstrap that produces the intervals. Used where no closed form exists
  (paired differences in cross-validated R²).

:func:`holm` adjusts a family of p-values. Pure numpy / scipy; runs in `.venv-ml`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

from stats import BOOTSTRAP_SEED, N_BOOTSTRAP


def cluster_robust_ols(df: pd.DataFrame, y: str, xcols: list[str],
                       cluster: str = "recording_id") -> pd.DataFrame:
    """OLS of ``y`` on ``xcols`` (+ intercept) with CR1 cluster-robust inference.

    Returns one row per regressor: estimate, standard error, t, p, and a 95%
    t-interval. CR1 is the Stata default: the sandwich estimator scaled by
    G/(G−1) · (N−1)/(N−K).
    """
    X = np.column_stack([np.ones(len(df))] + [df[c].to_numpy(float) for c in xcols])
    yv = df[y].to_numpy(float)
    n, k = X.shape
    bread = np.linalg.inv(X.T @ X)
    beta = bread @ X.T @ yv
    resid = yv - X @ beta
    groups = df[cluster].to_numpy()
    meat = np.zeros((k, k))
    uniq = pd.unique(groups)
    for g in uniq:
        s = X[groups == g].T @ resid[groups == g]
        meat += np.outer(s, s)
    G = len(uniq)
    cov = bread @ meat @ bread * (G / (G - 1)) * ((n - 1) / (n - k))
    se = np.sqrt(np.diag(cov))
    t = beta / se
    dof = G - 1
    crit = sps.t.ppf(0.975, dof)
    out = pd.DataFrame({"term": ["intercept", *xcols], "estimate": beta, "se": se, "t": t,
                        "p": 2 * sps.t.sf(np.abs(t), dof),
                        "lo": beta - crit * se, "hi": beta + crit * se})
    out.attrs.update(n=n, n_clusters=G, cov=cov)
    return out


def wald_test(fit: pd.DataFrame, terms: list[str]) -> tuple[float, float, int]:
    """Joint test that ``terms`` are all zero, from a :func:`cluster_robust_ols` fit.

    Returns ``(F, p, q)``. F-scaled Wald statistic on (q, G − 1) degrees of freedom.
    """
    idx = [list(fit.term).index(t) for t in terms]
    b = fit.estimate.to_numpy()[idx]
    V = fit.attrs["cov"][np.ix_(idx, idx)]
    q = len(idx)
    F = float(b @ np.linalg.solve(V, b) / q)
    return F, float(sps.f.sf(F, q, fit.attrs["n_clusters"] - 1)), q


def bootstrap_draws(df: pd.DataFrame, statistic, cluster: str = "recording_id",
                    n_boot: int = N_BOOTSTRAP, seed: int = BOOTSTRAP_SEED) -> tuple[float, np.ndarray]:
    """Point estimate and the bootstrap distribution, resampling whole recordings.

    The same sampling scheme and seed as `stats.cluster_bootstrap_ci`, so a
    p-value from these draws agrees with the interval reported beside it.
    """
    point = statistic(df)
    groups = [np.asarray(v) for v in df.groupby(cluster, sort=True).indices.values()]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), size=len(groups))
        v = statistic(df.take(np.concatenate([groups[i] for i in pick])))
        if v is not None and np.isfinite(v):
            vals.append(v)
    return point, np.asarray(vals)


def bootstrap_p(draws: np.ndarray, null: float = 0.0) -> float:
    """Two-sided bootstrap p-value: twice the smaller tail beyond ``null``.

    Floored at 1/(B+1): with B draws nothing smaller can be resolved, and
    reporting p = 0 would claim more than the bootstrap knows.
    """
    b = len(draws)
    tail = min(np.mean(draws <= null), np.mean(draws >= null))
    return float(max(min(1.0, 2 * tail), 1.0 / (b + 1)))


def holm(pvals: list[float] | np.ndarray) -> np.ndarray:
    """Holm–Bonferroni adjusted p-values, in the input order."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj
