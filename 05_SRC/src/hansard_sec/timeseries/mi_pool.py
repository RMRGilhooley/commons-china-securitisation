"""Combining multi-parameter Wald tests across multiple imputations (decision log 2026-12-08).

Two standard rules, each giving an F statistic, its degrees of freedom and a p-value for H0: Q = 0,
where Q is the k coefficients a directed Granger test sets to zero:

- D1 (Li, Raghunathan and Rubin 1991): pools the coefficients and their covariance matrices.
  Denominator df as in Li et al., with a Barnard and Rubin (1999)-type small-sample adjustment for
  the complete-data residual df `df_com` (the VAR has few residual df).
- D2 (Li, Meng, Raghunathan and Rubin 1991): pools only the m Wald chi-square statistics.

See van Buuren (2018), *Flexible Imputation of Missing Data*, 2nd edn, section 5.3. The rule used in
the main analysis is chosen by the calibrated simulation (`timeseries.mi.combine`).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2
from scipy.stats import f as f_dist


def _f_sf(stat: float, df1: float, df2: float) -> float:
    """Upper tail of F(df1, df2); the chi-square limit when df2 is infinite."""
    return float(chi2.sf(stat * df1, df1)) if np.isinf(df2) else float(f_dist.sf(stat, df1, df2))


@dataclass(frozen=True)
class Pooled:
    stat: float      # F statistic
    df1: float
    df2: float
    p: float
    riv: float       # average relative increase in variance due to missingness (r1 or r2)


def d1(Q: np.ndarray, U: np.ndarray, df_com: float | None = None) -> Pooled:
    """Q: (m, k) estimates; U: (m, k, k) their covariance matrices (here HC3)."""
    Q, U = np.asarray(Q, float), np.asarray(U, float)
    m, k = Q.shape
    qbar, ubar = Q.mean(axis=0), U.mean(axis=0)
    B = np.cov(Q, rowvar=False, ddof=1).reshape(k, k) if m > 1 else np.zeros((k, k))
    ubar_inv = np.linalg.inv(ubar)
    r1 = (1 + 1 / m) * np.trace(B @ ubar_inv) / k
    stat = float(qbar @ ubar_inv @ qbar / (k * (1 + r1)))
    t = k * (m - 1)
    if r1 <= 0:
        nu = np.inf
    elif t > 4:
        nu = 4 + (t - 4) * (1 + (1 - 2 / t) / r1) ** 2
    else:
        nu = t * (1 + 1 / k) * (1 + 1 / r1) ** 2 / 2
    if df_com is not None:
        nu_obs = (df_com + 1) / (df_com + 3) * df_com / (1 + r1)
        nu = 1 / (1 / nu + 1 / nu_obs)
    return Pooled(stat, float(k), float(nu), _f_sf(stat, k, nu), float(r1))


def d2(W: np.ndarray, k: int) -> Pooled:
    """W: the m Wald chi-square statistics, each with k degrees of freedom."""
    W = np.asarray(W, float)
    m = len(W)
    r2 = (1 + 1 / m) * np.var(np.sqrt(np.clip(W, 0, None)), ddof=1) if m > 1 else 0.0
    stat = float((W.mean() / k - (m + 1) / (m - 1) * r2) / (1 + r2)) if m > 1 else float(W[0] / k)
    nu = np.inf if r2 <= 0 else k ** (-3 / m) * (m - 1) * (1 + 1 / r2) ** 2
    p = 1.0 if stat <= 0 else _f_sf(stat, k, nu)
    return Pooled(max(stat, 0.0), float(k), float(nu), p, float(r2))
