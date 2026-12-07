"""Wild cluster bootstrap and two-way clustered SE for the H3 role terms."""
import numpy as np
import pandas as pd

from hansard_sec.leadscore import inference as inf
from hansard_sec.robustness import power_sim as ps
from hansard_sec.robustness.month_fe_sim import _cluster_var


def _panel(rng, n_mps=80, T=20, n_roles=10, gamma=0.0):
    k = np.repeat(np.arange(n_mps), T)
    t = np.tile(np.arange(T), n_mps)
    role = np.zeros(n_mps, dtype=int)
    role[:n_roles] = 1
    D = rng.normal(size=k.size)
    Dm = rng.normal(size=k.size)
    Y = 0.2 * D + gamma * D * role[k] + 0.1 * Dm + rng.normal(size=T)[t] + rng.normal(size=k.size)
    return pd.DataFrame({"k": k, "t": t, "D": D, "Dminus": Dm, "Y": Y}), role


def test_webb_weights_have_mean_zero_and_unit_variance():
    assert abs(inf.WEBB.mean()) < 1e-12 and abs(np.mean(inf.WEBB ** 2) - 1) < 1e-12


def test_twoway_var_matches_the_simulation_formula():
    rng = np.random.default_rng(0)
    w = rng.normal(size=300)
    g1, g2 = rng.integers(0, 30, 300), rng.integers(0, 12, 300)
    cell = g1 * 100 + g2
    expected = _cluster_var(w, g1) + _cluster_var(w, g2) - _cluster_var(w, cell)
    expected = expected if expected > 0 else max(_cluster_var(w, g1), _cluster_var(w, g2))
    assert np.isclose(inf.twoway_var(w, g1, g2), expected)
    W = np.column_stack([w, 2 * w])
    assert np.allclose(inf.twoway_var(W, g1, g2), [expected, 4 * expected])


def test_ols_t_matches_fit_within():
    df, role = _panel(np.random.default_rng(1), gamma=0.3)
    X, y, k, t = ps.within_design(df, role)
    res = ps.fit_within(df, role)
    o = inf.ols_t(X, y, 1, k, t)
    assert np.isclose(o["coef"], res["gamma"]) and np.isclose(o["se"], res["se_gamma"])


def test_bootstrap_rejects_a_strong_effect_and_not_a_null_one():
    df, role = _panel(np.random.default_rng(2), gamma=0.8)
    X, y, k, t = ps.within_design(df, role)
    strong = inf.wild_cluster_bootstrap(X, y, 1, k, t, np.random.default_rng(3), B=199)
    df0, role0 = _panel(np.random.default_rng(4), gamma=0.0)
    X0, y0, k0, t0 = ps.within_design(df0, role0)
    null = inf.wild_cluster_bootstrap(X0, y0, 1, k0, t0, np.random.default_rng(5), B=199)
    assert strong["p_boot"] < 0.01 and null["p_boot"] > 0.05
    unres = inf.wild_cluster_bootstrap(X, y, 1, k, t, np.random.default_rng(3), B=199, impose_null=False,
                                       weights="rademacher")
    assert unres["p_boot"] < 0.01


def test_calibrated_leadscore_with_bootstrap_keeps_conventional_results():
    months = [f"{2015 + i // 12}-{i % 12 + 1:02d}" for i in range(36)]
    monthly = pd.DataFrame({"month": months, "n_china_entries": [40] * 36, "participation": [0.1] * 36})
    d = ps.LeadDesign(n_mps=120, n_roles=22)
    _, a = ps.run_leadscore_calibrated(ps_params(), monthly, 0.2, reps=1, d=d, seed_tag=853)
    cfg = {"B": 49, "weights": "webb", "impose_null": True}
    _, b = ps.run_leadscore_calibrated(ps_params(), monthly, 0.2, reps=1, d=d, seed_tag=853, bootstrap=cfg)
    assert "reject_wcb" in b
    pd.testing.assert_frame_equal(a, b.drop(columns="reject_wcb"))


def ps_params():
    from hansard_sec.config import load_params
    return load_params()
