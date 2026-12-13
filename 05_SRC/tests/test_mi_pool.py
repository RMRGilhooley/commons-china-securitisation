"""Combining Wald tests across imputations (D1, D2)."""
import numpy as np
from scipy.stats import chi2, f as f_dist

from hansard_sec.timeseries import mi_pool


def test_identical_imputations_reduce_to_the_complete_data_test():
    q = np.array([0.3, -0.1])
    V = np.array([[0.04, 0.01], [0.01, 0.09]])
    W = float(q @ np.linalg.solve(V, q))
    p1 = mi_pool.d1(np.tile(q, (5, 1)), np.tile(V, (5, 1, 1)))
    assert np.isclose(p1.stat, W / 2) and abs(p1.riv) < 1e-12 and np.isclose(p1.p, chi2.sf(W, 2))
    p1c = mi_pool.d1(np.tile(q, (5, 1)), np.tile(V, (5, 1, 1)), df_com=40)
    assert np.isclose(p1c.p, f_dist.sf(W / 2, 2, 40 * 41 / 43))
    p2 = mi_pool.d2(np.full(5, W), k=2)
    assert np.isclose(p2.stat, W / 2) and abs(p2.riv) < 1e-12


def test_between_imputation_variance_weakens_the_evidence():
    rng = np.random.default_rng(0)
    q = np.array([0.3, -0.1])
    V = np.array([[0.04, 0.01], [0.01, 0.09]])
    Q = q + rng.normal(0, 0.1, (20, 2))
    base = mi_pool.d1(np.tile(Q.mean(0), (20, 1)), np.tile(V, (20, 1, 1)))
    pooled = mi_pool.d1(Q, np.tile(V, (20, 1, 1)))
    assert pooled.riv > 0 and pooled.stat < base.stat and pooled.p > base.p


def test_null_p_values_are_roughly_uniform():
    """Under H0, with modest missing information, D1 and D2 reject at about the nominal rate."""
    rng = np.random.default_rng(1)
    k, m, reps, rej1, rej2 = 2, 20, 2000, 0, 0
    V = np.eye(k) * 0.05
    for _ in range(reps):
        common = rng.multivariate_normal(np.zeros(k), V)
        Q = common + rng.normal(0, 0.07, (m, k))           # between-imputation noise
        U = np.tile(V, (m, 1, 1))
        W = np.einsum("ik,kl,il->i", Q, np.linalg.inv(V), Q)
        rej1 += mi_pool.d1(Q, U).p < 0.05
        rej2 += mi_pool.d2(W, k).p < 0.05
    assert 0.02 < rej1 / reps < 0.08 and 0.0 < rej2 / reps < 0.10
