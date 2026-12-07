"""Inference for the H3 role terms: two-way clustered SEs and a wild cluster bootstrap.

Few MPs hold some roles (the select committee group is about 22 MPs), and the two-way clustered
standard error then over-rejects for that role's interaction term (Appendix G.3). The p-values used
for the Benjamini-Hochberg decisions on the role terms therefore come from a wild cluster bootstrap
(params leadscore.wild_bootstrap), with the conventional p-values reported alongside.

The bootstrap resamples whole MP clusters: every observation of MP k is multiplied by the same
draw v_k from the Webb six-point distribution (or Rademacher). With impose_null (the restricted
"WCR" bootstrap), the data are rebuilt from the model estimated without the tested term, and each
draw's t-statistic uses the same two-way clustered SE (MP, period) as the main estimate.

Input conventions: X and y are already transformed for the fixed effects (within-MP demeaning;
weighted demeaning and multiplication by sqrt(weight) for WLS), so the bootstrap clusters must be
the MPs (or nest them) for the restricted fit to stay valid.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])


def _indicator(groups: np.ndarray) -> sparse.csr_matrix:
    _, idx = np.unique(groups, return_inverse=True)
    n = len(idx)
    return sparse.csr_matrix((np.ones(n), (idx, np.arange(n))), shape=(idx.max() + 1, n))


def twoway_var(w: np.ndarray, g1: np.ndarray, g2: np.ndarray) -> np.ndarray:
    """Two-way clustered variance of sum(w) for each column of w (Cameron-Gelbach-Miller form).

    w is n or n x B (scores c_i * u_i). If the two-way variance is not positive, the larger of the
    two one-way variances is used (as in the simulations).
    """
    W = w[:, None] if w.ndim == 1 else w
    cell = np.unique(np.column_stack([g1, g2]), axis=0, return_inverse=True)[1].ravel()
    v1 = np.square(_indicator(g1) @ W).sum(axis=0)
    v2 = np.square(_indicator(g2) @ W).sum(axis=0)
    v12 = np.square(_indicator(cell) @ W).sum(axis=0)
    v = v1 + v2 - v12
    v = np.where(v > 0, v, np.maximum(v1, v2))
    return v if w.ndim > 1 else v[0]


def ols_t(X: np.ndarray, y: np.ndarray, j: int, g1: np.ndarray, g2: np.ndarray) -> dict[str, float]:
    """Coefficient j, its two-way clustered SE and t-statistic."""
    xtx_inv = np.linalg.inv(X.T @ X)
    coef = xtx_inv @ (X.T @ y)
    u = y - X @ coef
    c = X @ xtx_inv[:, j]
    se = float(np.sqrt(twoway_var(c * u, g1, g2)))
    return {"coef": float(coef[j]), "se": se, "t": float(coef[j] / se)}


def wild_cluster_bootstrap(X: np.ndarray, y: np.ndarray, j: int, g1: np.ndarray, g2: np.ndarray,
                           rng: np.random.Generator, B: int = 999, weights: str = "webb",
                           impose_null: bool = True, boot_clusters: np.ndarray | None = None
                           ) -> dict[str, float]:
    """Two-sided wild cluster bootstrap p-value for H0: coefficient j = 0.

    g1, g2: the two clustering dimensions of the SE (MP, period). boot_clusters: the clusters whose
    observations share a bootstrap weight (default g1, the MPs).
    """
    boot = g1 if boot_clusters is None else boot_clusters
    _, bidx = np.unique(boot, return_inverse=True)
    G = bidx.max() + 1
    xtx_inv = np.linalg.inv(X.T @ X)
    proj = X @ xtx_inv                        # n x K, so that coef = proj' y
    c = proj[:, j]
    main = ols_t(X, y, j, g1, g2)
    if impose_null:
        Xr = np.delete(X, j, axis=1)
        fit = Xr @ np.linalg.lstsq(Xr, y, rcond=None)[0]
        centre = 0.0
    else:
        fit = X @ (xtx_inv @ (X.T @ y))
        centre = main["coef"]
    resid = y - fit
    if weights == "webb":
        v = WEBB[rng.integers(0, 6, size=(G, B))]
    elif weights == "rademacher":
        v = rng.choice([-1.0, 1.0], size=(G, B))
    else:
        raise ValueError(f"unknown bootstrap weights: {weights}")
    Ystar = fit[:, None] + resid[:, None] * v[bidx]           # n x B
    coef_star = proj.T @ Ystar                                  # K x B
    Ustar = Ystar - X @ coef_star
    se_star = np.sqrt(twoway_var(c[:, None] * Ustar, g1, g2))
    t_star = (coef_star[j] - centre) / se_star
    p = float(np.mean(np.abs(t_star) >= abs(main["t"])))
    return {**main, "p_boot": p, "B": B}
