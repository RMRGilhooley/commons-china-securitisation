"""Known-answer simulation: does a sitting-month fixed effect bias the H3 LeadScore regression?

The outcome Y_{k,t} is the forward change in the rest of the House. It is almost the same for every
MP in a given month, so a sitting-month fixed effect removes it. What is left are within-month
differences created by the random reference groups and by leaving MP k out of them. This module
measures what that does to the role interaction gamma (D x role), with and without leadership in
the simulated data, by fitting the same panels with and without a month fixed effect.

The reference groups follow the Methodology: for each (k, t), MPs other than k who are active in
t - eta, t and t + eta are split at random into three disjoint groups Q^D, Q^Y, Q^Delta, each of at
least `min_group_size` MPs. One split per (k, t) is used; stacking R splits changes precision, not
the expected value, so it is not needed to show bias.

Simulation design constants live in SimDesign below; they describe the check, not the analysis.
eta, the minimum group size and the seed come from config/params.yaml.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SimDesign:
    n_mps: int = 120            # MPs in the simulated House
    n_leaders: int = 15         # MPs whose deviation the House follows (role = 1)
    n_months: int = 150         # sitting months (about 15 years)
    p_active: float = 0.8       # chance an MP speaks on the topic in a given month
    house_shock_sd: float = 0.1  # month-to-month shock to the House's position
    reps: int = 200             # replications per scenario


# scenario -> (leadership strength lambda, noise SD of leaders, noise SD of followers)
SCENARIOS: dict[str, tuple[float, float, float]] = {
    "No leadership, equal noise": (0.0, 0.5, 0.5),
    "No leadership, leaders noisier": (0.0, 0.8, 0.4),
    "Leadership, equal noise": (0.5, 0.5, 0.5),
    "Leadership, leaders noisier": (0.5, 0.8, 0.4),
}


def simulate_panel(rng: np.random.Generator, d: SimDesign, lam: float, sd_lead: float,
                   sd_follow: float) -> tuple[np.ndarray, np.ndarray]:
    """Return z (n_mps x n_months, NaN where the MP is inactive) and the role vector (1 = leader).

    The House's position h_t moves by lam times the mean deviation of the leaders who spoke in the
    previous month, plus a shock. Each active MP's stance is h_t plus their own noise.
    """
    n, T = d.n_mps, d.n_months
    role = np.zeros(n, dtype=int)
    role[: d.n_leaders] = 1
    sd = np.where(role == 1, sd_lead, sd_follow)
    e = rng.normal(0.0, 1.0, (n, T)) * sd[:, None]
    active = rng.random((n, T)) < d.p_active
    h = np.zeros(T)
    for t in range(1, T):
        spoke = active[: d.n_leaders, t - 1]
        lead_dev = e[: d.n_leaders, t - 1][spoke].mean() if spoke.any() else 0.0
        h[t] = h[t - 1] + lam * lead_dev + rng.normal(0.0, d.house_shock_sd)
    z = np.where(active, h[None, :] + e, np.nan)
    return z, role


def split_groups(rng: np.random.Generator, others: np.ndarray,
                 min_group: int) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Split `others` at random into three disjoint groups, or None if any would be too small."""
    if len(others) < 3 * min_group:
        return None
    q_d, q_y, q_delta = np.array_split(rng.permutation(others), 3)
    return q_d, q_y, q_delta


def leadscore_vars(rng: np.random.Generator, z: np.ndarray, eta: int,
                   min_group: int) -> pd.DataFrame:
    """D, Y and Delta^- for every eligible (k, t), as defined in the Methodology."""
    n, T = z.shape
    active = ~np.isnan(z)
    rows = []
    for t in range(eta, T - eta):
        pool = np.flatnonzero(active[:, t - eta] & active[:, t] & active[:, t + eta])
        for k in np.flatnonzero(active[:, t]):
            groups = split_groups(rng, pool[pool != k], min_group)
            if groups is None:
                continue
            q_d, q_y, q_delta = groups
            rows.append((
                k, t,
                z[k, t] - z[q_d, t].mean(),
                z[q_y, t + eta].mean() - z[q_y, t].mean(),
                z[q_delta, t].mean() - z[q_delta, t - eta].mean(),
            ))
    return pd.DataFrame(rows, columns=["k", "t", "D", "Y", "Dminus"])


def _dummies(codes: np.ndarray, drop_first: bool) -> np.ndarray:
    levels, idx = np.unique(codes, return_inverse=True)
    m = np.zeros((len(codes), len(levels)))
    m[np.arange(len(codes)), idx] = 1.0
    return m[:, 1:] if drop_first else m


def _cluster_var(w: np.ndarray, groups: np.ndarray) -> float:
    """Sum over clusters of (sum of w within cluster)^2."""
    _, idx = np.unique(groups, return_inverse=True)
    return float(np.square(np.bincount(idx, weights=w)).sum())


def fit(df: pd.DataFrame, role: np.ndarray, month_fe: bool) -> dict[str, float]:
    """OLS of Y on D, D x role, Delta^- and MP fixed effects, with either a month fixed effect or a
    linear trend. Returns beta1 (D), gamma (D x role) and gamma's two-way clustered SE (MP, month).
    """
    r = role[df["k"].to_numpy()]
    t = df["t"].to_numpy()
    core = np.column_stack([df["D"], df["D"] * r, df["Dminus"]])
    mp = _dummies(df["k"].to_numpy(), drop_first=False)          # absorbs the intercept
    extra = _dummies(t, drop_first=True) if month_fe else (t - t.mean())[:, None].astype(float)
    X = np.column_stack([core, mp, extra])
    y = df["Y"].to_numpy()
    xtx = X.T @ X
    coef = np.linalg.solve(xtx, X.T @ y)
    u = y - X @ coef
    # Influence of each observation on gamma: row of (X'X)^{-1} for column 1, times x_i * u_i.
    a = np.linalg.solve(xtx, np.eye(X.shape[1])[:, 1])
    w = (X @ a) * u
    k = df["k"].to_numpy()
    cell = k * (t.max() + 1) + t
    v = _cluster_var(w, k) + _cluster_var(w, t) - _cluster_var(w, cell)
    if v <= 0:  # CGM two-way variance can be negative; fall back to the larger one-way variance
        v = max(_cluster_var(w, k), _cluster_var(w, t))
    return {"beta1": coef[0], "gamma": coef[1], "se_gamma": float(np.sqrt(v))}


def run(params: dict, design: SimDesign = SimDesign()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run every scenario. Returns (replication-level results, summary table)."""
    eta = int(params["leadscore"]["eta"])
    min_group = int(params["leadscore"]["min_group_size"])
    root = np.random.SeedSequence([int(params["seed"]), 85])  # 85: LeadScore stage number
    rows = []
    for s_idx, (name, (lam, sd_l, sd_f)) in enumerate(SCENARIOS.items()):
        for rep, ss in enumerate(root.spawn(len(SCENARIOS))[s_idx].spawn(design.reps)):
            rng = np.random.default_rng(ss)
            z, role = simulate_panel(rng, design, lam, sd_l, sd_f)
            df = leadscore_vars(rng, z, eta, min_group)
            for month_fe in (False, True):  # same simulated panel for both specifications
                res = fit(df, role, month_fe)
                rows.append({"scenario": name, "leadership": lam > 0, "month_fe": month_fe,
                             "rep": rep, "n_obs": len(df), **res})
    reps = pd.DataFrame(rows)
    reps["reject"] = (reps["gamma"] / reps["se_gamma"]).abs() > 1.96
    summary = (
        reps.groupby(["scenario", "month_fe"], sort=False)
        .agg(mean_gamma=("gamma", "mean"), sd_gamma=("gamma", "std"),
             mean_se=("se_gamma", "mean"), reject_rate=("reject", "mean"),
             mean_beta1=("beta1", "mean"), reps=("rep", "count"))
        .reset_index()
    )
    summary["specification"] = np.where(summary["month_fe"], "Month FE", "No month FE (primary)")
    for key, val in asdict(design).items():
        summary[f"design_{key}"] = val
    summary["eta"], summary["min_group_size"] = eta, min_group
    return reps, summary
