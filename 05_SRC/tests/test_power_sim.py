"""Power simulations (Appendix G): building blocks and a small end-to-end run."""
import dataclasses

import numpy as np

from hansard_sec.config import load_params
from hansard_sec.robustness import power_sim as ps

PARAMS = load_params()


def test_fallback_triggers_when_a_group_is_often_below_minimum():
    n = np.array([[10, 2, 10, 10], [10, 2, 10, 10], [10, 10, 10, 10], [10, 10, 10, 10]])  # 2 + 2 >= 3 once paired
    y, fallback = ps.build_series(n, np.ones(n.shape, dtype=float), 3, 0.10)
    assert fallback and y.shape == (2, 4) and not np.isnan(y).any()


def test_holm_step_down():
    rej = ps.holm({"a": 0.001, "b": 0.02, "c": 0.04}, 0.05)
    assert rej == {"a": True, "b": True, "c": True}
    rej = ps.holm({"a": 0.001, "b": 0.04, "c": 0.04}, 0.05)
    assert rej == {"a": True, "b": False, "c": False}


def test_granger_detects_strong_lead():
    rng = np.random.default_rng(1)
    d = ps.GrangerDesign(n_months=300, innovation_sd=0.5, entry_sd=0.1)
    _, y = ps.simulate_groups(rng, d, {"gov": 50, "opp": 50, "sc": 50, "other": 50}, 0.5)
    pv = ps.granger_tests(y, PARAMS)
    assert pv[("gov", "opp")] < 0.01


def test_small_runs():
    g_reps, g_sum = ps.run_granger(PARAMS, dataclasses.replace(ps.GrangerDesign(), reps=2))
    l_reps, l_sum = ps.run_leadscore(PARAMS, ps.LeadDesign(n_mps=120, n_roles=20, n_months=40, reps=1))
    assert len(g_sum) == len(ps.GRANGER_SCENARIOS) and len(l_sum) == len(ps.LEAD_SCENARIOS)


def test_paired_period_below_minimum_stays_missing():
    n = np.array([[10, 1, 10, 10], [10, 1, 10, 10], [10, 10, 10, 10], [10, 10, 10, 10]])
    y, fallback = ps.build_series(n, np.ones(n.shape, dtype=float), 3, 0.10)
    assert fallback and np.isnan(y[0, 1]) and not np.isnan(y[1]).any()


def test_aggregate_is_entry_weighted():
    n = np.array([[1, 3], [3, 1]])
    y = np.array([[0.0, 1.0], [4.0, np.nan]])
    tot, agg = ps._aggregate(n, y, np.array(["q1", "q1"]))
    assert tot.tolist() == [[4, 4]] and np.allclose(agg, [[3.0, 0.75]])


def test_to_quarters_averages_active_months():
    z = np.array([[1.0, np.nan, 3.0, np.nan]])
    out = ps._to_quarters(z, np.array(["a", "a", "a", "b"]))
    assert out[0, 0] == 2.0 and np.isnan(out[0, 1])


def test_interpolate_fills_short_interior_gaps_only():
    y = np.array([[0.0], [np.nan], [2.0], [np.nan], [np.nan], [np.nan], [6.0], [np.nan]])
    out = ps.interpolate_gaps(y, 2)
    assert out[1, 0] == 1.0 and np.isnan(out[3:6, 0]).all() and np.isnan(out[7, 0])


def test_pairwise_granger_detects_strong_lead():
    rng = np.random.default_rng(2)
    d = ps.GrangerDesign(n_months=300, innovation_sd=0.5, entry_sd=0.1)
    _, y = ps.simulate_groups(rng, d, {"gov": 50, "opp": 50, "sc": 50, "other": 50}, 0.5)
    pv = ps.granger_tests(y[:, [0, 1]], PARAMS, groups=["gov", "opp"], tests=[("gov", "opp"), ("opp", "gov")])
    assert pv[("gov", "opp")] < 0.01 and set(pv) == {("gov", "opp"), ("opp", "gov")}


def test_real_split_uses_observed_counts_and_keeps_earlier_seeds():
    import pandas as pd
    import pytest

    months = [f"{2015 + i // 12}-{i % 12 + 1:02d}" for i in range(36)]
    rng = np.random.default_rng(0)
    by = pd.DataFrame({"month": months, **{c: rng.integers(3, 12, 36) for c in ps.ROLE_COLS.values()}})
    monthly = pd.DataFrame({"month": months, "n_china_entries": by[list(ps.ROLE_COLS.values())].sum(axis=1)})
    real = ps.real_counts(monthly, by)
    assert real.shape == (36, 4) and (real[:, 0] == by["government_frontbench"]).all()
    n, _ = ps._sim_calibrated(np.random.default_rng(1), monthly["n_china_entries"].to_numpy(float),
                              "real", 0.2, ps.GrangerDesign(), real)
    assert (n == real).all()
    _, s = ps.run_granger_calibrated(PARAMS, monthly, reps=2, real=real, seed_tag=812)
    _, o = ps.run_granger_options(PARAMS, monthly, reps=2, real=real, seed_tag=813)
    assert set(s["split"]) == {"real"} and len(s) == 6 and set(o["split"]) == {"real"} and len(o) == 12
    bad = by.assign(other=by["other"] + 1)
    with pytest.raises(ValueError):
        ps.real_counts(monthly, bad)


def test_pairwise_interp_runs_and_leadscore_records_role_holders():
    import pandas as pd

    months = [f"{2015 + i // 12}-{i % 12 + 1:02d}" for i in range(36)]
    monthly = pd.DataFrame({"month": months, "n_china_entries": [40] * 36, "participation": [0.1] * 36})
    _, o = ps.run_granger_options(PARAMS, monthly, reps=2, seed_tag=814, methods=("pairwise_interp",))
    assert set(o["method"]) == {"pairwise_interp"} and len(o) == 12
    _, l = ps.run_leadscore_calibrated(PARAMS, monthly, 0.1, reps=1,
                                       d=ps.LeadDesign(n_mps=120, n_roles=22), seed_tag=853)
    assert set(l["role_holders"]) == {22}


def test_granger_mi_with_identical_imputations_matches_the_complete_data_test():
    rng = np.random.default_rng(3)
    _, y = ps.simulate_groups(rng, ps.GrangerDesign(n_months=120), {"gov": 20, "opp": 10, "sc": 10, "other": 40}, 0.3)
    pv = ps.granger_tests(y, PARAMS)
    res = ps.granger_tests_mi(np.repeat(y[None], 5, axis=0), PARAMS)
    for t, p in pv.items():
        assert abs(res["d1"][t] - p) < 0.02            # D1 with no between-imputation variance ~ HC3 F
    assert res["riv"] < 1e-9


def test_longest_complete_slice_matches_run():
    y = np.ones((10, 2))
    y[[2, 7], 0] = np.nan
    assert np.array_equal(y[ps.longest_complete_slice(y)], ps.longest_complete_run(y))
