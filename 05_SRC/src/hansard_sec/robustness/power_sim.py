"""Known-answer power simulations for the Granger tests (H1, H2a, H2b) and the LeadScore model (H3).

Both use ASSUMED data sparsity, to show before pre-registration whether the procedures can detect a
realistic effect. They are to be rerun with the real counts of China entries once retrieval is done.

Granger: four group series (government frontbench, Opposition frontbench, select committee, all other
MPs) follow a stable VAR(1) and are observed through monthly means of a Poisson number of entries.
The analysis then runs as in the Methodology: at least `min_entries_per_group_month` entries per
group-month; two-month periods if any group is missing in more than `max_missing_share` of months;
the longest unbroken stretch; ADF/KPSS classification; lag order by HQ up to p_max within the
degrees-of-freedom rule; Toda-Yamamoto augmented lags; HC3 Wald F tests; Holm over the six tests.
The Portmanteau lag increase, the controls other than a trend, and the wild bootstrap are omitted.

LeadScore: MPs speak on China in a month with an MP-specific probability drawn from a Beta
distribution, so a few MPs speak often and most rarely. Role holders lead: the House moves by lambda
times their mean deviation in the previous month. The primary specification (MP fixed effects, a
trend, two-way clustered SEs) is fitted to one random split per (k, t).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..leadscore.inference import wild_cluster_bootstrap
from .month_fe_sim import _cluster_var, leadscore_vars

GROUPS = ["gov", "opp", "sc", "other"]
TESTS = {  # hypothesis -> directed tests (u, v): u Granger-precedes v
    "H1": [("gov", "opp"), ("gov", "sc"), ("gov", "other")],
    "H2a": [("sc", "gov")],
    "H2b": [("opp", "gov"), ("other", "gov")],
}


# ---------------------------------------------------------------------------------------------
# Granger
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class GrangerDesign:
    n_months: int = 150
    own_ar: float = 0.6            # persistence of each group's latent stance
    innovation_sd: float = 0.15    # month-to-month shock to a group's latent stance
    entry_sd: float = 1.0          # spread of single entries around the group's latent stance
    reps: int = 200


GRANGER_SCENARIOS: dict[str, tuple[dict[str, float], float]] = {
    # name -> (mean entries per group-month, lead of government frontbench over the other groups)
    "Sparse, no lead": ({"gov": 8, "opp": 4, "sc": 4, "other": 15}, 0.0),
    "Sparse, lead 0.2": ({"gov": 8, "opp": 4, "sc": 4, "other": 15}, 0.2),
    "Sparse, lead 0.4": ({"gov": 8, "opp": 4, "sc": 4, "other": 15}, 0.4),
    "Moderate, no lead": ({"gov": 20, "opp": 10, "sc": 10, "other": 40}, 0.0),
    "Moderate, lead 0.2": ({"gov": 20, "opp": 10, "sc": 10, "other": 40}, 0.2),
    "Moderate, lead 0.4": ({"gov": 20, "opp": 10, "sc": 10, "other": 40}, 0.4),
}


def simulate_groups(rng, d: GrangerDesign, mean_entries: dict[str, float], lead: float):
    """Return entry counts n (T x 4) and entry-weighted group means ybar (T x 4, NaN where n = 0)."""
    K, burn = len(GROUPS), 50
    A = d.own_ar * np.eye(K)
    A[1:, 0] = lead                                   # gov -> opp, sc, other
    mu = np.zeros(K)
    lat = np.empty((d.n_months, K))
    for t in range(-burn, d.n_months):
        mu = A @ mu + rng.normal(0.0, d.innovation_sd, K)
        if t >= 0:
            lat[t] = mu
    n = rng.poisson([mean_entries[g] for g in GROUPS], (d.n_months, K))
    with np.errstate(divide="ignore", invalid="ignore"):
        ybar = lat + rng.normal(0.0, 1.0, lat.shape) * d.entry_sd / np.sqrt(n)
    ybar[n == 0] = np.nan
    return n, ybar


def build_series(n, ybar, min_entries: int, max_missing: float):
    """Apply the minimum and the two-month fallback; return (series, fallback_used)."""
    if ((n < min_entries).mean(axis=0) > max_missing).any():
        T2 = n.shape[0] // 2
        n2 = n[: 2 * T2].reshape(T2, 2, -1)
        y2 = np.nan_to_num(ybar[: 2 * T2]).reshape(T2, 2, -1)
        tot = n2.sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            y = (n2 * y2).sum(axis=1) / tot
        return np.where(tot >= min_entries, y, np.nan), True
    return np.where(n >= min_entries, ybar, np.nan), False


def longest_complete_run(y: np.ndarray) -> np.ndarray:
    ok = ~np.isnan(y).any(axis=1)
    best, cur, best_end = 0, 0, 0
    for i, v in enumerate(ok):
        cur = cur + 1 if v else 0
        if cur > best:
            best, best_end = cur, i + 1
    return y[best_end - best: best_end]


def integration_order(x: np.ndarray, adf_p: float, kpss_p: float) -> int:
    from statsmodels.tsa.stattools import adfuller, kpss

    for d in range(3):
        s = np.diff(x, n=d) if d else x
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pa = adfuller(s, regression="ct", autolag="AIC",
                          maxlag=int(12 * (len(s) / 100) ** 0.25))[1]
            pk = kpss(s, regression="ct", nlags=int(4 * (len(s) / 100) ** 0.25))[1]
        if pa < adf_p and pk > kpss_p:
            return d
    return 2


def _lagged(y: np.ndarray, L: int):
    """Regressors [const, trend, lags 1..L of all groups] and targets, aligned."""
    T, K = y.shape
    rows = T - L
    X = [np.ones(rows), np.arange(rows, dtype=float)]
    for j in range(1, L + 1):
        X.extend(y[L - j: T - j, k] for k in range(K))
    return np.column_stack(X), y[L:]


def _hq(y: np.ndarray, L: int, start: int) -> float:
    X, Y = _lagged(y[start - L:], L)
    U = Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]
    T, K = U.shape
    sign, logdet = np.linalg.slogdet(U.T @ U / T)
    return logdet + 2 * np.log(np.log(T)) * (K * X.shape[1]) / T


def _hc3_parts(X, y, cols) -> tuple[np.ndarray, np.ndarray, int]:
    """OLS coefficients `cols`, their HC3 covariance, and the residual df."""
    xtx_inv = np.linalg.inv(X.T @ X)
    b = xtx_inv @ X.T @ y
    u = y - X @ b
    h = np.einsum("ij,jk,ik->i", X, xtx_inv, X)
    meat = (X * (u / (1 - h))[:, None] ** 2).T @ X
    V = xtx_inv @ meat @ xtx_inv
    return b[cols], V[np.ix_(cols, cols)], X.shape[0] - X.shape[1]


def _hc3_f(X, y, cols) -> tuple[float, int, int]:
    r, V, df = _hc3_parts(X, y, cols)
    W = float(r @ np.linalg.solve(V, r))
    return W / len(cols), len(cols), df


def select_order(y: np.ndarray, params: dict) -> tuple[int, int] | None:
    """(lag order p, extra TY lags d_max) for the VAR of the columns of `y`, or None if the series
    is too short: d_max from ADF/KPSS, p by Hannan-Quinn within the residual-df rule."""
    ts = params["timeseries"]
    nu_min, p_max = int(ts["nu_min"]), int(ts["var"]["p_max"])
    T, K = y.shape
    dim_g = 1                                                    # trend only in the simulation
    if T < 40:
        return None
    d_max = max(integration_order(y[:, k], ts["i0_rule"]["adf_p_lt"], ts["i0_rule"]["kpss_p_gt"])
                for k in range(K))

    def df_ok(p):
        L = p + d_max
        return T - L - (K * L + 1 + dim_g) >= nu_min

    feasible = [p for p in range(max(1, d_max), p_max + 1) if df_ok(p)]
    if not feasible:
        return None
    start = max(feasible) + d_max
    return min(feasible, key=lambda q: _hq(y, q + d_max, start)), d_max


def granger_tests(y: np.ndarray, params: dict, groups: list[str] = GROUPS,
                  tests: list[tuple[str, str]] | None = None) -> dict[tuple[str, str], float] | None:
    """p-values of the directed tests (default: the six in TESTS) in a VAR of `groups`, or None if
    the series is too short to estimate."""
    from scipy.stats import f as f_dist

    K = len(groups)
    order = select_order(y, params)
    if order is None:
        return None
    p, d_max = order
    X, Y = _lagged(y, p + d_max)
    idx = {g: i for i, g in enumerate(groups)}
    if tests is None:
        tests = [t for ts_ in TESTS.values() for t in ts_]
    out = {}
    for u, v in tests:
        cols = [2 + (j - 1) * K + idx[u] for j in range(1, p + 1)]   # lags 1..p only (TY)
        F, df1, df2 = _hc3_f(X, Y[:, idx[v]], cols)
        out[(u, v)] = float(f_dist.sf(F, df1, df2))
    return out


def holm(pvals: dict, alpha: float) -> dict:
    keys = sorted(pvals, key=pvals.get)
    m, reject, still = len(keys), {}, True
    for i, k in enumerate(keys):
        still = still and pvals[k] <= alpha / (m - i)
        reject[k] = still
    return reject


def run_granger(params: dict, d: GrangerDesign = GrangerDesign()) -> pd.DataFrame:
    ts = params["timeseries"]
    root = np.random.SeedSequence([int(params["seed"]), 80])   # 80: time-series stage number
    rows = []
    for s_idx, (name, (entries, lead)) in enumerate(GRANGER_SCENARIOS.items()):
        for rep, ss in enumerate(root.spawn(len(GRANGER_SCENARIOS))[s_idx].spawn(d.reps)):
            rng = np.random.default_rng(ss)
            n, ybar = simulate_groups(rng, d, entries, lead)
            y, fallback = build_series(n, ybar, int(ts["min_entries_per_group_month"]),
                                       float(ts["max_missing_share"]))
            y = longest_complete_run(y)
            pv = granger_tests(y, params)
            row = {"scenario": name, "lead": lead, "rep": rep, "fallback": fallback,
                   "periods_used": len(y), "feasible": pv is not None}
            rej = holm(pv, float(ts["holm_alpha"])) if pv else {}
            for h, tests in TESTS.items():
                row[h] = any(rej.get(t, False) for t in tests)
            row["any"] = any(rej.values()) if rej else False
            rows.append(row)
    reps = pd.DataFrame(rows)
    summary = (reps.groupby("scenario", sort=False)
               .agg(feasible=("feasible", "mean"), fallback=("fallback", "mean"),
                    periods=("periods_used", "median"), H1=("H1", "mean"), H2a=("H2a", "mean"),
                    H2b=("H2b", "mean"), any_test=("any", "mean"), reps=("rep", "count"))
               .reset_index())
    return reps, summary


# ---------------------------------------------------------------------------------------------
# LeadScore
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class LeadDesign:
    n_mps: int = 650
    n_roles: int = 100              # role holders (e.g. the government frontbench)
    n_months: int = 150
    beta_shape_a: float = 1.0       # MP activity ~ Beta(a, b); the mean is set per scenario
    house_shock_sd: float = 0.1
    stance_sd: float = 0.5          # noise in an MP's monthly stance around the House's position
    reps: int = 100


LEAD_SCENARIOS: dict[str, tuple[float, float]] = {
    # name -> (mean monthly chance an MP speaks on China, leadership lambda)
    "Activity 0.10, no lead": (0.10, 0.0),
    "Activity 0.10, lead 0.3": (0.10, 0.3),
    "Activity 0.20, no lead": (0.20, 0.0),
    "Activity 0.20, lead 0.3": (0.20, 0.3),
    "Activity 0.35, no lead": (0.35, 0.0),
    "Activity 0.35, lead 0.3": (0.35, 0.3),
}


def simulate_house(rng, d: LeadDesign, mean_activity: float, lam: float):
    n, T = d.n_mps, d.n_months
    b = d.beta_shape_a * (1 - mean_activity) / mean_activity
    p = rng.beta(d.beta_shape_a, b, n)
    active = rng.random((n, T)) < p[:, None]
    role = np.zeros(n, dtype=int)
    role[rng.choice(n, d.n_roles, replace=False)] = 1
    e = rng.normal(0.0, d.stance_sd, (n, T))
    h = np.zeros(T)
    for t in range(1, T):
        spoke = active[:, t - 1] & (role == 1)
        lead_dev = e[spoke, t - 1].mean() if spoke.any() else 0.0
        h[t] = h[t - 1] + lam * lead_dev + rng.normal(0.0, d.house_shock_sd)
    return np.where(active, h[None, :] + e, np.nan), role


def within_design(df: pd.DataFrame, role: np.ndarray):
    """Within-MP demeaned design (D, D x role, Delta^-, trend) and outcome; returns X, y, k, t."""
    k, t = df["k"].to_numpy(), df["t"].to_numpy()
    r = role[k]
    cols = np.column_stack([df["D"], df["D"] * r, df["Dminus"], t.astype(float)])
    y = df["Y"].to_numpy()
    _, inv = np.unique(k, return_inverse=True)
    cnt = np.bincount(inv)

    def demean(v):
        if v.ndim == 1:
            return v - (np.bincount(inv, v) / cnt)[inv]
        return np.column_stack([demean(v[:, j]) for j in range(v.shape[1])])

    return demean(cols), demean(y), k, t


def fit_within(df: pd.DataFrame, role: np.ndarray) -> dict[str, float] | None:
    """Primary specification by within-MP demeaning: Y on D, D x role, Delta^-, trend; MP FE."""
    X, yd, k, t = within_design(df, role)
    xtx = X.T @ X
    if np.linalg.matrix_rank(X) < X.shape[1]:   # e.g. too few role holders in the data
        return None
    coef = np.linalg.solve(xtx, X.T @ yd)
    u = yd - X @ coef
    a = np.linalg.solve(xtx, np.eye(X.shape[1])[:, 1])
    w = (X @ a) * u
    cell = k * (t.max() + 1) + t
    v = _cluster_var(w, k) + _cluster_var(w, t) - _cluster_var(w, cell)
    if v <= 0:
        v = max(_cluster_var(w, k), _cluster_var(w, t))
    return {"gamma": coef[1], "se_gamma": float(np.sqrt(v))}


def run_leadscore(params: dict, d: LeadDesign = LeadDesign()) -> tuple[pd.DataFrame, pd.DataFrame]:
    eta = int(params["leadscore"]["eta"])
    min_group = int(params["leadscore"]["min_group_size"])
    root = np.random.SeedSequence([int(params["seed"]), 851])
    rows = []
    for s_idx, (name, (act, lam)) in enumerate(LEAD_SCENARIOS.items()):
        for rep, ss in enumerate(root.spawn(len(LEAD_SCENARIOS))[s_idx].spawn(d.reps)):
            rng = np.random.default_rng(ss)
            z, role = simulate_house(rng, d, act, lam)
            df = leadscore_vars(rng, z, eta, min_group)
            row = {"scenario": name, "activity": act, "lead": lam, "rep": rep, "n_obs": len(df),
                   "n_mps_used": df["k"].nunique() if len(df) else 0}
            res = fit_within(df, role) if len(df) >= 50 and df["k"].nunique() >= 10 else None
            if res is not None:
                row.update(res, feasible=True, reject=abs(res["gamma"] / res["se_gamma"]) > 1.96)
            else:
                row.update(gamma=np.nan, se_gamma=np.nan, feasible=False, reject=False)
            rows.append(row)
    reps = pd.DataFrame(rows)
    summary = (reps.groupby("scenario", sort=False)
               .agg(n_obs=("n_obs", "median"), mps=("n_mps_used", "median"),
                    feasible=("feasible", "mean"), mean_gamma=("gamma", "mean"),
                    reject=("reject", "mean"), reps=("rep", "count"))
               .reset_index())
    return reps, summary


# ---------------------------------------------------------------------------------------------
# Calibrated to the stage-27 feasibility counts (keyword proxy; counts only, no stance)
# ---------------------------------------------------------------------------------------------
GROUP_SPLITS = {  # assumed shares of China entries by group, set before the roles stage
    "typical": {"gov": 0.20, "opp": 0.10, "sc": 0.10, "other": 0.60},
    "thin": {"gov": 0.15, "opp": 0.05, "sc": 0.07, "other": 0.73},
}
# Split "real": the observed China entries per group and sitting month from the roles stage
# (06_Outputs/Tables/roles_china_monthly_by_group.csv), used as they are (no Poisson draw).
ROLE_COLS = {"gov": "government_frontbench", "opp": "opposition_frontbench",
             "sc": "select_committee", "other": "other"}


def real_counts(monthly: pd.DataFrame, by_group: pd.DataFrame) -> np.ndarray:
    """Months x groups matrix of observed China entries, aligned to the feasibility months."""
    m = monthly[["month", "n_china_entries"]].merge(by_group, on="month", how="left", validate="1:1")
    n = m[[ROLE_COLS[g] for g in GROUPS]].to_numpy(dtype=float)
    if np.isnan(n).any() or not np.array_equal(n.sum(axis=1), m["n_china_entries"].to_numpy(dtype=float)):
        raise ValueError("group counts do not match the monthly China totals")
    return n.astype(int)




def _aggregate(n: np.ndarray, ybar: np.ndarray, labels: np.ndarray):
    """Entry-weighted aggregation of consecutive sitting months into the periods in `labels`."""
    keys, idx = np.unique(labels, return_inverse=True)
    K = n.shape[1]
    tot = np.zeros((len(keys), K))
    num = np.zeros((len(keys), K))
    np.add.at(tot, idx, n)
    np.add.at(num, idx, n * np.nan_to_num(ybar))
    with np.errstate(divide="ignore", invalid="ignore"):
        y = num / tot
    return tot, y


def run_granger_calibrated(params: dict, monthly: pd.DataFrame, reps: int = 200,
                           d: GrangerDesign = GrangerDesign(), real: np.ndarray | None = None,
                           seed_tag: int = 802) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Real monthly China-entry totals x assumed group shares; by month or by quarter.

    With `real` (from real_counts) only the "real" split is run, under its own seed tag, so the
    assumed-split results are unchanged."""
    ts = params["timeseries"]
    min_n, max_miss = int(ts["min_entries_per_group_month"]), float(ts["max_missing_share"])
    totals = monthly["n_china_entries"].to_numpy(dtype=float)
    quarters = pd.PeriodIndex(monthly["month"], freq="M").asfreq("Q").astype(str).to_numpy()
    dd = GrangerDesign(n_months=len(totals), own_ar=d.own_ar, innovation_sd=d.innovation_sd,
                       entry_sd=d.entry_sd, reps=reps)
    splits = ["real"] if real is not None else list(GROUP_SPLITS)
    scen = [(split, period, lead) for split in splits for period in ("month", "quarter")
            for lead in (0.0, 0.2, 0.4)]
    root = np.random.SeedSequence([int(params["seed"]), seed_tag])
    rows = []
    for s_idx, (split, period, lead) in enumerate(scen):
        for rep, ss in enumerate(root.spawn(len(scen))[s_idx].spawn(reps)):
            rng = np.random.default_rng(ss)
            n, ybar = _sim_calibrated(rng, totals, split, lead, dd, real)
            if period == "month":
                y, fallback = build_series(n, ybar, min_n, max_miss)
            else:
                nq, yq = _aggregate(n, ybar, quarters)
                y, fallback = np.where(nq >= min_n, yq, np.nan), False
            y = longest_complete_run(y)
            pv = granger_tests(y, params)
            row = {"split": split, "period": period, "lead": lead, "rep": rep, "fallback": fallback,
                   "periods_used": len(y), "feasible": pv is not None}
            rej = holm(pv, float(ts["holm_alpha"])) if pv else {}
            for h, tests in TESTS.items():
                row[h] = any(rej.get(t, False) for t in tests)
            row["any"] = any(rej.values()) if rej else False
            rows.append(row)
    out = pd.DataFrame(rows)
    summary = (out.groupby(["split", "period", "lead"], sort=False)
               .agg(feasible=("feasible", "mean"), fallback=("fallback", "mean"),
                    periods=("periods_used", "median"), H1=("H1", "mean"), H2a=("H2a", "mean"),
                    H2b=("H2b", "mean"), any_test=("any", "mean"), reps=("rep", "count"))
               .reset_index())
    return out, summary


def simulate_house_profile(rng, d: LeadDesign, profile: np.ndarray, lam: float, beta_b: float):
    """Like simulate_house, but each month's activity is scaled by the real participation profile."""
    n, T = d.n_mps, len(profile)
    p = rng.beta(d.beta_shape_a, beta_b, n)
    scale = profile / profile.mean()
    active = rng.random((n, T)) < np.clip(p[:, None] * scale[None, :], 0, 1)
    role = np.zeros(n, dtype=int)
    role[rng.choice(n, d.n_roles, replace=False)] = 1
    e = rng.normal(0.0, d.stance_sd, (n, T))
    h = np.zeros(T)
    for t in range(1, T):
        spoke = active[:, t - 1] & (role == 1)
        lead_dev = e[spoke, t - 1].mean() if spoke.any() else 0.0
        h[t] = h[t - 1] + lam * lead_dev + rng.normal(0.0, d.house_shock_sd)
    return np.where(active, h[None, :] + e, np.nan), role


def _to_quarters(z: np.ndarray, quarters: np.ndarray) -> np.ndarray:
    keys, idx = np.unique(quarters, return_inverse=True)
    out = np.full((z.shape[0], len(keys)), np.nan)
    for j in range(len(keys)):
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out[:, j] = np.nanmean(z[:, idx == j], axis=1)
    return out


def run_leadscore_calibrated(params: dict, monthly: pd.DataFrame, mp_share_mean: float,
                             reps: int = 100, d: LeadDesign = LeadDesign(), seed_tag: int = 852,
                             bootstrap: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Activity ~ Beta(1, b) with the real mean share, scaled by the real monthly participation.

    d.n_roles sets the size of the role group (100: about the government frontbench; a smaller
    group, run under its own seed tag, for the select committee term).

    With `bootstrap` (params leadscore.wild_bootstrap), each fit also gets a wild cluster bootstrap
    p-value for gamma (reject_wcb). Its draws come from a separate stream, so the simulated data and
    the conventional results are the same as without it."""
    eta = int(params["leadscore"]["eta"])
    profile = monthly["participation"].to_numpy(dtype=float)
    quarters = pd.PeriodIndex(monthly["month"], freq="M").asfreq("Q").astype(str).to_numpy()
    b = d.beta_shape_a * (1 - mp_share_mean) / mp_share_mean
    scen = [(period, g, lam) for period in ("month", "quarter") for g in (5, 3) for lam in (0.0, 0.3)]
    root = np.random.SeedSequence([int(params["seed"]), seed_tag])
    rows = []
    for s_idx, (period, min_group, lam) in enumerate(scen):
        for rep, ss in enumerate(root.spawn(len(scen))[s_idx].spawn(reps)):
            rng = np.random.default_rng(ss)
            z, role = simulate_house_profile(rng, d, profile, lam, b)
            if period == "quarter":
                z = _to_quarters(z, quarters)
            df = leadscore_vars(rng, z, eta, min_group)
            row = {"role_holders": d.n_roles, "period": period, "min_group": min_group, "lead": lam,
                   "rep": rep, "n_obs": len(df), "n_mps_used": df["k"].nunique() if len(df) else 0,
                   "n_periods_used": df["t"].nunique() if len(df) else 0}
            res = fit_within(df, role) if len(df) >= 50 and df["k"].nunique() >= 10 else None
            if res is not None:
                row.update(res, feasible=True, reject=abs(res["gamma"] / res["se_gamma"]) > 1.96)
            else:
                row.update(gamma=np.nan, se_gamma=np.nan, feasible=False, reject=False)
            if bootstrap is not None:
                row["reject_wcb"] = False
                if res is not None:
                    X, yd, k, t = within_design(df, role)
                    brng = np.random.default_rng([int(params["seed"]), 860, seed_tag, s_idx, rep])
                    wb = wild_cluster_bootstrap(X, yd, 1, k, t, brng, B=int(bootstrap["B"]),
                                                weights=bootstrap["weights"],
                                                impose_null=bool(bootstrap["impose_null"]))
                    row["reject_wcb"] = wb["p_boot"] < 0.05
            rows.append(row)
    out = pd.DataFrame(rows)
    agg = dict(n_obs=("n_obs", "median"), mps=("n_mps_used", "median"),
               periods=("n_periods_used", "median"), feasible=("feasible", "mean"),
               mean_gamma=("gamma", "mean"), reject=("reject", "mean"), reps=("rep", "count"))
    if bootstrap is not None:
        agg["reject_wcb"] = ("reject_wcb", "mean")
    summary = out.groupby(["role_holders", "period", "min_group", "lead"], sort=False).agg(**agg).reset_index()
    return out, summary


# ---------------------------------------------------------------------------------------------
# Alternatives to the four-group, complete-case design (calibrated)
# ---------------------------------------------------------------------------------------------
PAIRS = [("gov", "opp"), ("gov", "sc"), ("gov", "other")]   # each pair gives two of the six tests


def interpolate_gaps(y: np.ndarray, max_gap: int) -> np.ndarray:
    """Linearly fill interior runs of at most `max_gap` missing periods, column by column."""
    out = y.copy()
    for k in range(y.shape[1]):
        col = out[:, k]
        miss = np.isnan(col)
        t = 0
        while t < len(col):
            if miss[t]:
                s0 = t
                while t < len(col) and miss[t]:
                    t += 1
                if s0 > 0 and t < len(col) and t - s0 <= max_gap:
                    col[s0:t] = np.interp(np.arange(s0, t), [s0 - 1, t], [col[s0 - 1], col[t]])
            else:
                t += 1
    return out


def _sim_calibrated(rng, totals: np.ndarray, split: str, lead: float, d: GrangerDesign,
                    real: np.ndarray | None = None):
    """Entries per group-month, then latent VAR(1) stances; noise scales with the counts."""
    K, burn = len(GROUPS), 50
    if split == "real":
        n = real.copy()
    else:
        n = rng.poisson(totals[:, None] * np.array([GROUP_SPLITS[split][g] for g in GROUPS]))
    A = d.own_ar * np.eye(K)
    A[1:, 0] = lead
    mu, lat = np.zeros(K), np.empty((len(totals), K))
    for t in range(-burn, len(totals)):
        mu = A @ mu + rng.normal(0.0, d.innovation_sd, K)
        if t >= 0:
            lat[t] = mu
    with np.errstate(divide="ignore", invalid="ignore"):
        ybar = lat + rng.normal(0.0, 1.0, lat.shape) * d.entry_sd / np.sqrt(n)
    ybar[n == 0] = np.nan
    return n, ybar


def run_granger_options(params: dict, monthly: pd.DataFrame, reps: int = 200,
                        d: GrangerDesign = GrangerDesign(), real: np.ndarray | None = None,
                        seed_tag: int = 803, methods: tuple[str, ...] = ("pairwise", "interpolate")
                        ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Two-group VARs (observed periods only, or "pairwise_interp" with short gaps interpolated as
    in the main analysis), and the four-group VAR with short gaps interpolated."""
    ts = params["timeseries"]
    min_n, max_miss = int(ts["min_entries_per_group_month"]), float(ts["max_missing_share"])
    max_gap = int(ts["interp_max_gap"])
    totals = monthly["n_china_entries"].to_numpy(dtype=float)
    quarters = pd.PeriodIndex(monthly["month"], freq="M").asfreq("Q").astype(str).to_numpy()
    splits = ["real"] if real is not None else list(GROUP_SPLITS)   # see run_granger_calibrated
    scen = [(method, split, period, lead) for method in methods
            for split in splits for period in ("month", "quarter") for lead in (0.0, 0.2, 0.4)]
    root = np.random.SeedSequence([int(params["seed"]), seed_tag])
    rows = []
    for s_idx, (method, split, period, lead) in enumerate(scen):
        for rep, ss in enumerate(root.spawn(len(scen))[s_idx].spawn(reps)):
            rng = np.random.default_rng(ss)
            n, ybar = _sim_calibrated(rng, totals, split, lead, d, real)
            if period == "month":
                y, fallback = build_series(n, ybar, min_n, max_miss)
            else:
                nq, yq = _aggregate(n, ybar, quarters)
                y, fallback = np.where(nq >= min_n, yq, np.nan), False
            pv, lengths = {}, []
            if method in ("pairwise", "pairwise_interp"):
                for u, v in PAIRS:
                    cols = [GROUPS.index(u), GROUPS.index(v)]
                    y2 = y[:, cols] if method == "pairwise" else interpolate_gaps(y[:, cols], max_gap)
                    y2 = longest_complete_run(y2)
                    lengths.append(len(y2))
                    res = granger_tests(y2, params, groups=[u, v], tests=[(u, v), (v, u)])
                    if res:
                        pv.update(res)
            else:
                y4 = longest_complete_run(interpolate_gaps(y, max_gap))
                lengths.append(len(y4))
                pv = granger_tests(y4, params) or {}
            n_tests = sum(len(t) for t in TESTS.values())
            row = {"method": method, "split": split, "period": period, "lead": lead, "rep": rep,
                   "fallback": fallback, "periods_used": float(np.median(lengths)),
                   "tests_estimable": len(pv) / n_tests}
            rej = holm(pv, float(ts["holm_alpha"])) if pv else {}   # Holm over the tests estimated
            for h, tests in TESTS.items():
                row[h] = any(rej.get(t, False) for t in tests)
            row["any"] = any(rej.values()) if rej else False
            rows.append(row)
    out = pd.DataFrame(rows)
    summary = (out.groupby(["method", "split", "period", "lead"], sort=False)
               .agg(tests_estimable=("tests_estimable", "mean"), fallback=("fallback", "mean"),
                    periods=("periods_used", "median"), H1=("H1", "mean"), H2a=("H2a", "mean"),
                    H2b=("H2b", "mean"), any_test=("any", "mean"), reps=("rep", "count"))
               .reset_index())
    return out, summary


# ---------------------------------------------------------------------------------------------
# Multiple imputation of short gaps (decision log 2026-12-08)
# ---------------------------------------------------------------------------------------------
def longest_complete_slice(y: np.ndarray) -> slice:
    """The rows of the longest run with no missing value in any column (as longest_complete_run)."""
    ok = ~np.isnan(y).any(axis=1)
    best, cur, best_end = 0, 0, 0
    for i, v in enumerate(ok):
        cur = cur + 1 if v else 0
        if cur > best:
            best, best_end = cur, i + 1
    return slice(best_end - best, best_end)


def granger_tests_mi(ys: np.ndarray, params: dict, groups: list[str] = GROUPS,
                     tests: list[tuple[str, str]] | None = None) -> dict[str, dict] | None:
    """Directed-test p-values combined across the m completed series `ys` (m x T x K), by D1 and D2.

    The lag order and the extra Toda-Yamamoto lags are chosen once, on the average of the completed
    series, so that every imputation fits the same model (the combining rules need this). Returns
    {"d1": {test: p}, "d2": {test: p}, "riv": mean relative increase in variance}, or None if the
    series is too short.
    """
    from ..timeseries import mi_pool

    K = len(groups)
    order = select_order(ys.mean(axis=0), params)
    if order is None:
        return None
    p, d_max = order
    idx = {g: i for i, g in enumerate(groups)}
    if tests is None:
        tests = [t for ts_ in TESTS.values() for t in ts_]
    parts = {t: ([], [], []) for t in tests}
    df_com = None
    for y in ys:
        X, Y = _lagged(y, p + d_max)
        for u, v in tests:
            cols = [2 + (j - 1) * K + idx[u] for j in range(1, p + 1)]
            r, V, df_com = _hc3_parts(X, Y[:, idx[v]], cols)
            Q, U, W = parts[(u, v)]
            Q.append(r)
            U.append(V)
            W.append(float(r @ np.linalg.solve(V, r)))
    out = {"d1": {}, "d2": {}, "riv": []}
    for t, (Q, U, W) in parts.items():
        a = mi_pool.d1(np.array(Q), np.array(U), df_com=df_com)
        out["d1"][t] = a.p
        out["d2"][t] = mi_pool.d2(np.array(W), k=p).p
        out["riv"].append(a.riv)
    out["riv"] = float(np.mean(out["riv"]))
    return out


def run_granger_mi(params: dict, monthly: pd.DataFrame, reps: int = 1000,
                   d: GrangerDesign = GrangerDesign(), real: np.ndarray | None = None,
                   splits: tuple[str, ...] | None = None, seed_tag: int = 817
                   ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Four-group VAR, main design (sitting months with the two-month fallback): short gaps filled
    by linear interpolation and by multiple imputation on the SAME simulated data, so the methods
    are compared replication by replication. Imputed tests are combined by D1 and by D2."""
    from ..timeseries import impute as mi

    ts = params["timeseries"]
    min_n, max_miss = int(ts["min_entries_per_group_month"]), float(ts["max_missing_share"])
    max_gap, alpha = int(ts["interp_max_gap"]), float(ts["holm_alpha"])
    spec = mi.spec_from_params(params)
    totals = monthly["n_china_entries"].to_numpy(dtype=float)
    dd = GrangerDesign(n_months=len(totals), own_ar=d.own_ar, innovation_sd=d.innovation_sd,
                       entry_sd=d.entry_sd, reps=reps)
    if splits is None:
        splits = ("real",) if real is not None else tuple(GROUP_SPLITS)
    scen = [(split, lead) for split in splits for lead in (0.0, 0.2, 0.4)]
    root = np.random.SeedSequence([int(params["seed"]), seed_tag])
    all_tests = [t for ts_ in TESTS.values() for t in ts_]
    rows = []
    for s_idx, (split, lead) in enumerate(scen):
        for rep, ss in enumerate(root.spawn(len(scen))[s_idx].spawn(reps)):
            rng = np.random.default_rng(ss)
            n, ybar = _sim_calibrated(rng, totals, split, lead, dd, real if split == "real" else None)
            y, fallback = build_series(n, ybar, min_n, max_miss)
            mask = mi.short_gap_mask(y, max_gap)
            filled = interpolate_gaps(y, max_gap)
            stretch = longest_complete_slice(filled)
            base = {"split": split, "lead": lead, "rep": rep, "fallback": fallback,
                    "periods_used": stretch.stop - stretch.start,
                    "filled_share": float(mask[stretch].mean())}
            pvs = {"linear": granger_tests(filled[stretch], params)}
            ys = mi.impute_series(y, rng, spec, max_gap)[:, stretch]
            res = granger_tests_mi(ys, params) if mask[stretch].any() else None
            if res is None and pvs["linear"] is not None and not mask[stretch].any():
                res = {"d1": pvs["linear"], "d2": pvs["linear"], "riv": 0.0}   # nothing imputed
            pvs["mi_d1"] = res["d1"] if res else None
            pvs["mi_d2"] = res["d2"] if res else None
            for method, pv in pvs.items():
                row = {**base, "method": method, "estimable": pv is not None,
                       "riv": res["riv"] if (res and method != "linear") else np.nan}
                rej = holm(pv, alpha) if pv else {}
                for h, tests in TESTS.items():
                    row[h] = any(rej.get(t, False) for t in tests)
                row["any"] = any(rej.values()) if rej else False
                # size diagnostic: share of the six tests rejecting at 5%, unadjusted
                row["raw_rej"] = float(np.mean([pv[t] < 0.05 for t in all_tests])) if pv else np.nan
                rows.append(row)
    out = pd.DataFrame(rows)
    summary = (out.groupby(["split", "lead", "method"], sort=False)
               .agg(estimable=("estimable", "mean"), fallback=("fallback", "mean"),
                    periods=("periods_used", "median"), filled_share=("filled_share", "mean"),
                    riv=("riv", "mean"), raw_rej=("raw_rej", "mean"), H1=("H1", "mean"),
                    H2a=("H2a", "mean"), H2b=("H2b", "mean"), any_test=("any", "mean"),
                    reps=("rep", "count"))
               .reset_index())
    return out, summary


def run_granger_mi_pairwise(params: dict, monthly: pd.DataFrame, real: np.ndarray, reps: int = 1000,
                            d: GrangerDesign = GrangerDesign(), seed_tag: int = 819
                            ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The three two-group VARs (robustness check), real split, main design: short gaps filled by
    linear interpolation and by multiple imputation on the same data. Each pair uses the columns of
    the four-group imputations (one imputation model for the whole system) and its own longest
    complete stretch. Holm runs over the six tests the three pairs give."""
    from ..timeseries import impute as mi

    ts = params["timeseries"]
    min_n, max_miss = int(ts["min_entries_per_group_month"]), float(ts["max_missing_share"])
    max_gap, alpha = int(ts["interp_max_gap"]), float(ts["holm_alpha"])
    spec = mi.spec_from_params(params)
    totals = monthly["n_china_entries"].to_numpy(dtype=float)
    dd = GrangerDesign(n_months=len(totals), own_ar=d.own_ar, innovation_sd=d.innovation_sd,
                       entry_sd=d.entry_sd, reps=reps)
    leads = (0.0, 0.2, 0.4)
    root = np.random.SeedSequence([int(params["seed"]), seed_tag])
    n_tests = sum(len(t) for t in TESTS.values())
    rows = []
    for s_idx, lead in enumerate(leads):
        for rep, ss in enumerate(root.spawn(len(leads))[s_idx].spawn(reps)):
            rng = np.random.default_rng(ss)
            n, ybar = _sim_calibrated(rng, totals, "real", lead, dd, real)
            y, fallback = build_series(n, ybar, min_n, max_miss)
            ys_full = mi.impute_series(y, rng, spec, max_gap)
            pvs, lengths, rivs = {"linear": {}, "mi_d1": {}, "mi_d2": {}}, [], []
            for u, v in PAIRS:
                cols = [GROUPS.index(u), GROUPS.index(v)]
                y2 = y[:, cols]
                filled = interpolate_gaps(y2, max_gap)
                st = longest_complete_slice(filled)
                lengths.append(st.stop - st.start)
                tests = [(u, v), (v, u)]
                lin = granger_tests(filled[st], params, groups=[u, v], tests=tests)
                if lin:
                    pvs["linear"].update(lin)
                if mi.short_gap_mask(y2, max_gap)[st].any():
                    res = granger_tests_mi(ys_full[:, st][:, :, cols], params, groups=[u, v], tests=tests)
                    if res:
                        pvs["mi_d1"].update(res["d1"])
                        pvs["mi_d2"].update(res["d2"])
                        rivs.append(res["riv"])
                elif lin:                                   # nothing imputed in this pair's stretch
                    pvs["mi_d1"].update(lin)
                    pvs["mi_d2"].update(lin)
            for method, pv in pvs.items():
                row = {"lead": lead, "rep": rep, "method": method, "fallback": fallback,
                       "periods_used": float(np.median(lengths)), "tests_estimable": len(pv) / n_tests,
                       "riv": float(np.mean(rivs)) if (rivs and method != "linear") else np.nan}
                rej = holm(pv, alpha) if pv else {}
                for h, tests in TESTS.items():
                    row[h] = any(rej.get(t, False) for t in tests)
                row["any"] = any(rej.values()) if rej else False
                rows.append(row)
    out = pd.DataFrame(rows)
    summary = (out.groupby(["lead", "method"], sort=False)
               .agg(tests_estimable=("tests_estimable", "mean"), periods=("periods_used", "median"),
                    riv=("riv", "mean"), H1=("H1", "mean"), H2a=("H2a", "mean"), H2b=("H2b", "mean"),
                    any_test=("any", "mean"), reps=("rep", "count"))
               .reset_index())
    return out, summary
