"""Multiple imputation of short gaps (EM with bootstrapping): building blocks and end to end."""
import numpy as np

from hansard_sec.config import load_params
from hansard_sec.robustness.power_sim import interpolate_gaps
from hansard_sec.timeseries import impute as mi

PARAMS = load_params()


def _var_series(rng, n=150, K=4, lead=0.3):
    A = 0.6 * np.eye(K)
    A[1:, 0] = lead
    y, mu = np.empty((n, K)), np.zeros(K)
    for t in range(-50, n):
        mu = A @ mu + rng.normal(0, 0.3, K)
        if t >= 0:
            y[t] = mu
    return y


def test_spec_from_params():
    spec = mi.spec_from_params(PARAMS)
    assert spec.m == 20 and spec.lags == 1 and spec.leads == 1 and spec.polytime == 2
    assert PARAMS["timeseries"]["gap_fill"] in ("multiple_imputation", "linear")


def test_short_gap_mask_matches_linear_interpolation():
    rng = np.random.default_rng(0)
    y = rng.normal(size=(40, 3))
    y[[0, 5, 6, 12, 13, 14, 20, 39], 0] = np.nan       # start, gap of 2, gap of 3, single, end
    y[[3, 30, 31], 1] = np.nan
    mask = mi.short_gap_mask(y, 2)
    filled = ~np.isnan(interpolate_gaps(y, 2)) & np.isnan(y)
    assert (mask == filled).all()
    assert mask[[5, 6, 20], 0].all() and not mask[[0, 12, 13, 14, 39], 0].any()


def test_design_matrix_lags_leads_time():
    y = np.arange(10, dtype=float).reshape(5, 2)
    X = mi.design_matrix(y, mi.MISpec(lags=1, leads=1, polytime=2))
    assert X.shape == (5, 2 + 2 + 2 + 2)
    assert np.isnan(X[0, 2:4]).all() and (X[1, 2:4] == y[0]).all()    # lag
    assert np.isnan(X[4, 4:6]).all() and (X[0, 4:6] == y[1]).all()    # lead


def test_em_on_complete_data_is_the_sample_moments():
    rng = np.random.default_rng(1)
    Z = rng.normal(size=(200, 3))
    mu, sigma, _, ok = mi.em_mvn(Z, ridge=0.0)
    assert ok
    assert np.allclose(mu, Z.mean(0)) and np.allclose(sigma, np.cov(Z.T, bias=True), atol=1e-6)


def test_em_recovers_covariance_with_missing_values():
    rng = np.random.default_rng(2)
    true = np.array([[1.0, 0.7, 0.3], [0.7, 1.0, 0.5], [0.3, 0.5, 1.0]])
    Z = rng.multivariate_normal(np.zeros(3), true, size=4000)
    Z[rng.random(Z.shape) < 0.2] = np.nan
    Z[np.isnan(Z).all(axis=1), 0] = 0.0
    _, sigma, _, ok = mi.em_mvn(Z, tol=1e-6)
    assert ok and np.abs(sigma - true).max() < 0.06


def test_ridge_is_amelias_prior():
    rng = np.random.default_rng(3)
    Z = rng.multivariate_normal(np.zeros(2), [[1, 0.8], [0.8, 1]], size=50)
    _, s0, _, _ = mi.em_mvn(Z, ridge=0.0)
    _, s1, _, _ = mi.em_mvn(Z, ridge=5.0)
    assert np.allclose(s1, (50 * s0 + 5 * np.eye(2)) / (50 + 5 + 2 + 2))   # Amelia em.cpp
    assert abs(s1[0, 1] / np.sqrt(s1[0, 0] * s1[1, 1])) < abs(s0[0, 1] / np.sqrt(s0[0, 0] * s0[1, 1]))


def test_impute_series_fills_only_short_gaps_and_varies():
    rng = np.random.default_rng(4)
    y = _var_series(rng)
    y[[10, 11, 40, 70, 71, 72, 149], 1] = np.nan
    y[[0, 90], 2] = np.nan
    spec = mi.MISpec(m=10)
    out = mi.impute_series(y, np.random.default_rng(5), spec, max_gap=2)
    mask = mi.short_gap_mask(y, 2)
    assert out.shape == (10, *y.shape)
    obs = ~np.isnan(y)
    assert all((o[obs] == y[obs]).all() for o in out)                    # observed cells untouched
    assert not np.isnan(out[:, mask]).any()                                # short gaps filled
    assert np.isnan(out[:, ~obs & ~mask]).all()                            # long and end gaps not
    assert out[:, mask].std(axis=0).min() > 0                              # imputations differ


def test_impute_series_is_reproducible_and_plausible():
    rng = np.random.default_rng(6)
    truth = _var_series(rng, n=200)
    y = truth.copy()
    holes = rng.choice(np.arange(5, 195), size=20, replace=False)
    y[holes, 0] = np.nan
    spec = mi.MISpec(m=40)
    a = mi.impute_series(y, np.random.default_rng(7), spec, max_gap=2)
    b = mi.impute_series(y, np.random.default_rng(7), spec, max_gap=2)
    assert np.array_equal(a, b, equal_nan=True)
    mask = mi.short_gap_mask(y, 2)
    err = a[:, mask].mean(axis=0) - truth[mask]
    assert np.sqrt(np.mean(err ** 2)) < truth[:, 0].std()                # better than the mean


def test_no_gaps_returns_copies():
    y = np.random.default_rng(8).normal(size=(30, 2))
    out = mi.impute_series(y, np.random.default_rng(9), mi.MISpec(m=3), max_gap=2)
    assert out.shape == (3, 30, 2) and (out == y).all()


def _amelia_available() -> bool:
    import shutil
    import subprocess
    if shutil.which("Rscript") is None:
        return False
    r = subprocess.run(["Rscript", "-e", "cat(requireNamespace('Amelia', quietly=TRUE))"],
                       capture_output=True, text=True)
    return r.stdout.strip().endswith("TRUE")


def test_matches_r_amelia():
    import pytest
    if not _amelia_available():
        pytest.skip("R Amelia not installed (Mac-only check)")
    from hansard_sec.robustness import amelia_check as ac
    _, s = ac.run(PARAMS, m=200, datasets=1)
    assert s.corr_means.iloc[0] > 0.95 and 0.9 < s.sd_ratio.iloc[0] < 1.1
