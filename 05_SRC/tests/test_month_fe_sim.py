"""Month fixed-effect simulation (Appendix G): reference groups and a small end-to-end run."""
import numpy as np

from hansard_sec.config import load_params
from hansard_sec.robustness.month_fe_sim import SimDesign, run, split_groups

PARAMS = load_params()


def test_groups_disjoint_exclude_k_and_respect_minimum():
    rng = np.random.default_rng(0)
    k, pool = 7, np.arange(40)
    q = split_groups(rng, pool[pool != k], min_group=5)
    sets = [set(g) for g in q]
    assert all(len(s) >= 5 for s in sets)
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert k not in set().union(*sets)
    assert split_groups(rng, np.arange(14), min_group=5) is None


def test_small_run_is_finite_and_reproducible():
    d = SimDesign(n_mps=40, n_leaders=5, n_months=30, reps=2)
    reps1, summary = run(PARAMS, d)
    reps2, _ = run(PARAMS, d)
    assert len(summary) == 8 and np.isfinite(reps1[["gamma", "se_gamma"]]).all().all()
    assert np.allclose(reps1["gamma"], reps2["gamma"])
