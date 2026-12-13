"""Check the Python EM-with-bootstrapping imputation against R Amelia (decision log 2026-12-08).

Both implementations impute the same simulated group series (a four-group VAR observed with noise,
with short gaps), with the imputation settings in `config/params.yaml`. Draws differ, so the check
compares, for each missing cell, the mean and spread of many imputations. Agreement means the
Python module reproduces Amelia's imputation model; it says nothing about the Granger tests.
Needs R with the Amelia package (Mac only; not part of the SCRTP pipeline).
"""
from __future__ import annotations

import dataclasses
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..timeseries import impute as mi

GROUPS = ["gov", "opp", "sc", "other"]
R_SCRIPT = Path(__file__).with_name("amelia_check.R")


def simulate(rng, n: int = 200, lead: float = 0.3, gap_share: float = 0.08) -> np.ndarray:
    """A stable VAR(1) with a government lead, observed as noisy group means, with gaps of one or
    two periods placed at random in the interior of each series."""
    K = len(GROUPS)
    A = 0.6 * np.eye(K)
    A[1:, 0] = lead
    mu, y = np.zeros(K), np.empty((n, K))
    for t in range(-50, n):
        mu = A @ mu + rng.normal(0.0, 0.15, K)
        if t >= 0:
            y[t] = mu
    y += rng.normal(0.0, 0.25, y.shape)
    for k in range(K):
        n_gaps = int(round(gap_share * n / 1.5))
        starts = rng.choice(np.arange(2, n - 4, 4), size=n_gaps, replace=False)   # gaps never touch
        for s in starts:
            y[s:s + rng.integers(1, 3), k] = np.nan
    return y


def run_amelia(y: np.ndarray, spec: mi.MISpec, m: int, seed: int) -> np.ndarray:
    """R Amelia's m imputations of `y`, shape (m, n, K)."""
    n, K = y.shape
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "in.csv", Path(tmp) / "out.csv"
        pd.DataFrame(y, columns=GROUPS).assign(t=np.arange(1, n + 1)).to_csv(src, index=False, na_rep="NA")
        subprocess.run(["Rscript", str(R_SCRIPT), str(src), str(dst), str(m), str(spec.lags),
                        str(spec.leads), str(spec.polytime), str(spec.ridge_prior_share * n), str(seed)],
                       check=True, capture_output=True, text=True)
        out = pd.read_csv(dst).sort_values(["imp", "t"])
    return out[GROUPS].to_numpy(dtype=float).reshape(m, n, K)


def run(params: dict, m: int = 500, datasets: int = 3, seed_tag: int = 816
        ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-cell comparison and a one-row-per-dataset summary."""
    spec = mi.spec_from_params(params)
    max_gap = int(params["timeseries"]["interp_max_gap"])
    root = np.random.SeedSequence([int(params["seed"]), seed_tag])
    cells, summary = [], []
    for ds, ss in enumerate(root.spawn(datasets)):
        rng = np.random.default_rng(ss)
        y = simulate(rng)
        mask = mi.short_gap_mask(y, max_gap)
        py = mi.impute_series(y, rng, dataclasses.replace(spec, m=m), max_gap)[:, mask]
        r = run_amelia(y, spec, m, seed=int(rng.integers(1, 2**31 - 1)))[:, mask]
        t_idx, k_idx = np.nonzero(mask)
        df = pd.DataFrame({"dataset": ds, "period": t_idx, "group": [GROUPS[k] for k in k_idx],
                           "python_mean": py.mean(0), "amelia_mean": r.mean(0),
                           "python_sd": py.std(0, ddof=1), "amelia_sd": r.std(0, ddof=1)})
        cells.append(df)
        se_diff = np.sqrt((df.python_sd ** 2 + df.amelia_sd ** 2) / m)   # Monte Carlo SE of the difference
        summary.append({"dataset": ds, "cells": len(df), "imputations": m,
                        "corr_means": np.corrcoef(df.python_mean, df.amelia_mean)[0, 1],
                        "mean_abs_diff_over_sd": float((np.abs(df.python_mean - df.amelia_mean)
                                                        / df.amelia_sd).mean()),
                        "share_diff_within_2se": float((np.abs(df.python_mean - df.amelia_mean)
                                                        <= 2 * se_diff).mean()),
                        "sd_ratio": float(df.python_sd.mean() / df.amelia_sd.mean())})
    return pd.concat(cells, ignore_index=True), pd.DataFrame(summary)
