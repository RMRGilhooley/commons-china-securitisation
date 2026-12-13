"""Load locked parameters and machine-specific paths.

DISS_PROFILE=local|scrtp|blythe selects config/paths.<profile>.yaml (default: local).
DISS_ROOT overrides the repo root if the package is installed elsewhere.
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

# 05_SRC/src/hansard_sec/config.py -> parents[3] is the repo root
ROOT = Path(os.environ.get("DISS_ROOT", Path(__file__).resolve().parents[3]))


def load_params() -> dict:
    with open(ROOT / "config" / "params.yaml") as f:
        return yaml.safe_load(f)


def load_paths(profile: str | None = None) -> dict:
    profile = profile or os.environ.get("DISS_PROFILE", "local")
    with open(ROOT / "config" / f"paths.{profile}.yaml") as f:
        raw = yaml.safe_load(f)
    out = {}
    for k, v in raw.items():
        if isinstance(v, str):
            v = os.path.expandvars(v.replace("${REPO}", str(ROOT)))
            if k != "profile":
                v = Path(v)
        out[k] = v
    return out
