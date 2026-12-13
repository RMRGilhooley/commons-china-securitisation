"""Multiple imputation of short gaps in the group stance series (EM with bootstrapping).

Recommended by the supervisor (December 2026) in place of linear interpolation; decision log 2026-12-08.
The algorithm is that of Amelia II (Honaker, King and Blackwell 2011, BibTeX key `honaker:2011`). No
Python port of Amelia exists, so it is implemented here and checked against R Amelia
(`hansard_sec.robustness.amelia_check`). For each of the m imputations:

1. draw a bootstrap sample of the periods (rows);
2. fit a multivariate normal to the bootstrap sample by EM, with Amelia's ridge prior, which shrinks
   the covariances towards zero (see `em_mvn`);
3. draw each missing value of the ORIGINAL data from its normal distribution conditional on the
   observed values in the same row, under the parameters from step 2.

The bootstrap carries the uncertainty of the parameters into the imputations, and the conditional draw
carries the uncertainty of each value. The imputation model has one row per period and one column per
group series (wide format, so that each group's series informs the others), plus lags and leads of
each series, a polynomial in time and any exogenous controls. As in Amelia, the lag and lead columns
are imputed as separate variables and then discarded.

Only the cells that linear interpolation would fill are filled: interior runs of at most
`interp_max_gap` missing periods. Longer gaps stay missing and still bound the usable stretch.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MISpec:
    m: int = 20
    lags: int = 1
    leads: int = 1
    polytime: int = 2
    ridge_prior_share: float = 0.01
    tol: float = 1e-4
    max_iter: int = 1000


def spec_from_params(params: dict) -> MISpec:
    mi = params["timeseries"]["mi"]
    if mi["algorithm"] != "emb":
        raise ValueError(f"unknown imputation algorithm {mi['algorithm']!r}")
    return MISpec(m=int(mi["m"]), lags=int(mi["lags"]), leads=int(mi["leads"]),
                  polytime=int(mi["polytime"]), ridge_prior_share=float(mi["ridge_prior_share"]),
                  tol=float(mi["tol"]), max_iter=int(mi["max_iter"]))


# ---------------------------------------------------------------------------------------------
# Which cells are filled
# ---------------------------------------------------------------------------------------------
def short_gap_mask(y: np.ndarray, max_gap: int) -> np.ndarray:
    """True for missing cells in interior runs of at most `max_gap` periods (the cells that
    linear interpolation fills); False everywhere else, including gaps at either end."""
    y = np.asarray(y, dtype=float)
    mask = np.zeros(y.shape, dtype=bool)
    for k in range(y.shape[1]):
        miss = np.isnan(y[:, k])
        t = 0
        while t < len(miss):
            if miss[t]:
                s0 = t
                while t < len(miss) and miss[t]:
                    t += 1
                if s0 > 0 and t < len(miss) and t - s0 <= max_gap:
                    mask[s0:t, k] = True
            else:
                t += 1
    return mask


# ---------------------------------------------------------------------------------------------
# Imputation model
# ---------------------------------------------------------------------------------------------
def design_matrix(y: np.ndarray, spec: MISpec, exog: np.ndarray | None = None) -> np.ndarray:
    """Columns: the K series, their lags 1..L, leads 1..F, time^1..time^P, then `exog`.
    Lags and leads are missing where their source is missing or outside the sample."""
    y = np.asarray(y, dtype=float)
    n, K = y.shape
    cols = [y]
    for j in range(1, spec.lags + 1):
        lag = np.full((n, K), np.nan)
        lag[j:] = y[:-j]
        cols.append(lag)
    for j in range(1, spec.leads + 1):
        lead = np.full((n, K), np.nan)
        lead[:-j] = y[j:]
        cols.append(lead)
    # Powers of the raw period index 1..n, as in Amelia: the span is the same as with centred time,
    # but the ridge prior (applied after standardising each column) is not invariant to that choice.
    t = np.arange(1, n + 1, dtype=float)
    cols += [t[:, None] ** p for p in range(1, spec.polytime + 1)]
    if exog is not None:
        exog = np.asarray(exog, dtype=float)
        cols.append(exog.reshape(n, -1))
    return np.hstack(cols)


def _standardise(X: np.ndarray, keep_first: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Centre and scale each column on its observed values; drop columns (other than the first
    `keep_first`, the series themselves) with fewer than two observations or no variance."""
    mean = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0)
    n_obs = (~np.isnan(X)).sum(axis=0)
    usable = (n_obs >= 2) & (sd > 0)
    if not usable[:keep_first].all():
        raise ValueError("a group series has fewer than two observed values or no variance")
    keep = np.flatnonzero(usable)
    Z = (X[:, keep] - mean[keep]) / sd[keep]
    return Z, mean[keep], sd[keep], keep


# ---------------------------------------------------------------------------------------------
# EM for a multivariate normal with missing values
# ---------------------------------------------------------------------------------------------
def _patterns(Z: np.ndarray):
    """Group rows by their pattern of missing values: yields (rows, observed cols, missing cols)."""
    miss = np.isnan(Z)
    keys, inverse = np.unique(miss, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).ravel()
    for i, key in enumerate(keys):
        yield np.flatnonzero(inverse == i), np.flatnonzero(~key), np.flatnonzero(key)


def _conditional(mu, sigma, obs, mis, Zo):
    """Conditional mean (rows x |mis|) and covariance (|mis| x |mis|) of the missing columns."""
    if len(obs) == 0:
        return np.broadcast_to(mu[mis], (Zo.shape[0], len(mis))), sigma[np.ix_(mis, mis)]
    B = np.linalg.solve(sigma[np.ix_(obs, obs)], sigma[np.ix_(obs, mis)])
    mean = mu[mis] + (Zo - mu[obs]) @ B
    cov = sigma[np.ix_(mis, mis)] - sigma[np.ix_(mis, obs)] @ B
    return mean, cov


def em_mvn(Z: np.ndarray, ridge: float = 0.0, tol: float = 1e-4, max_iter: int = 1000
           ) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """Mean and covariance of a multivariate normal by EM, from data with missing values (NaN).

    `ridge` is Amelia's empirical prior (`empri`), in observations. As in Amelia's `emcore`
    (src/em.cpp, version 1.8.3), when it is positive each M-step's covariance is
    (n * S + ridge * I) / (n + ridge + p + 2) on the standardised scale, where S is the ML
    covariance and p the number of columns: covariances shrink towards zero and variances slightly.
    Amelia truncates `empri` to an integer; it is used here as given. Starts from mean 0 and the
    identity (the data are standardised). Returns (mu, sigma, iterations, converged).
    """
    n, p = Z.shape
    pats = list(_patterns(Z))
    mu, sigma = np.zeros(p), np.eye(p)
    for it in range(1, max_iter + 1):
        T1, T2 = np.zeros(p), np.zeros((p, p))
        for rows, obs, mis in pats:
            full = np.empty((len(rows), p))
            Zo = Z[np.ix_(rows, obs)]
            full[:, obs] = Zo
            if len(mis):
                mean, cov = _conditional(mu, sigma, obs, mis, Zo)
                full[:, mis] = mean
                T2[np.ix_(mis, mis)] += len(rows) * cov
            T1 += full.sum(axis=0)
            T2 += full.T @ full
        mu_new = T1 / n
        S = T2 / n - np.outer(mu_new, mu_new)
        sigma_new = (n * S + ridge * np.eye(p)) / (n + ridge + p + 2) if ridge > 0 else S
        sigma_new = (sigma_new + sigma_new.T) / 2
        delta = max(np.abs(mu_new - mu).max(), np.abs(sigma_new - sigma).max())
        mu, sigma = mu_new, sigma_new
        if delta < tol:
            return mu, sigma, it, True
    return mu, sigma, max_iter, False


def _mvn_draw(rng, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Rows of `mean` plus N(0, cov) noise; negative eigenvalues from rounding are set to zero."""
    w, V = np.linalg.eigh((cov + cov.T) / 2)
    root = V * np.sqrt(np.clip(w, 0.0, None))
    return mean + rng.standard_normal(mean.shape) @ root.T


# ---------------------------------------------------------------------------------------------
# EM with bootstrapping
# ---------------------------------------------------------------------------------------------
def emb_impute(X: np.ndarray, m: int, rng: np.random.Generator, ridge: float = 0.0, tol: float = 1e-4,
               max_iter: int = 1000, keep_first: int | None = None, max_tries: int = 20
               ) -> np.ndarray:
    """m completed copies of X (shape m x n x p), every missing cell drawn as in Amelia II.

    Columns are standardised on their observed values first and returned on the original scale;
    unusable columns (see `_standardise`) are dropped from the model and left as they are. A
    bootstrap sample on which EM fails (a singular covariance) is redrawn, up to `max_tries` times.
    """
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    Z, mean, sd, keep = _standardise(X, keep_first if keep_first is not None else 0)
    pats = [(r, o, mi) for r, o, mi in _patterns(Z) if len(mi)]
    out = np.repeat(X[None], m, axis=0)
    for i in range(m):
        for _ in range(max_tries):
            boot = Z[rng.integers(0, n, n)]
            if (~np.isnan(boot)).sum(axis=0).min() < 2:
                continue
            try:
                mu, sigma, _, _ = em_mvn(boot, ridge=ridge, tol=tol, max_iter=max_iter)
                Zi = Z.copy()
                for rows, obs, mis in pats:
                    cmean, ccov = _conditional(mu, sigma, obs, mis, Z[np.ix_(rows, obs)])
                    Zi[np.ix_(rows, mis)] = _mvn_draw(rng, cmean, ccov)
                break
            except np.linalg.LinAlgError:
                continue
        else:
            raise RuntimeError(f"EM failed on {max_tries} bootstrap samples")
        out[i][:, keep] = Zi * sd + mean
    return out


def impute_series(y: np.ndarray, rng: np.random.Generator, spec: MISpec, max_gap: int,
                  exog: np.ndarray | None = None) -> np.ndarray:
    """m completed versions of the group series `y` (periods x groups), shape (m, n, K).

    Cells in interior gaps of at most `max_gap` periods are filled with the imputed values; every
    other cell is as observed, so longer gaps and gaps at either end stay missing.
    """
    y = np.asarray(y, dtype=float)
    n, K = y.shape
    mask = short_gap_mask(y, max_gap)
    out = np.repeat(y[None], spec.m, axis=0)
    if not mask.any():
        return out
    X = design_matrix(y, spec, exog)
    imp = emb_impute(X, spec.m, rng, ridge=spec.ridge_prior_share * n, tol=spec.tol,
                     max_iter=spec.max_iter, keep_first=K)
    out[:, mask] = imp[:, :, :K][:, mask]
    return out
