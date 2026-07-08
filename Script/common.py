#!/usr/bin/env python3
"""Shared data loading and utility helpers for the ANDV cruise-outbreak scripts.

Scripts 01, 03, and 04 each fit a variant of the same outbreak model and
previously re-implemented their own copies of CSV loading, status-file
writing, dependency checks, and LogNormal parameterization. This module is
the single source of truth for those pieces so the scripts stay in sync.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "Data"
TABLE_DIR = ROOT / "results" / "tables"
FIGURE_DIR = ROOT / "results" / "figures"
DIAG_DIR = ROOT / "results" / "model_diagnostics"

DAILY_INCIDENCE_PATH = DATA_DIR / "daily_incidence_updated_caseline_through20260527.csv"
CASE_LINE_PATH = DATA_DIR / "branching_cases_updated_caseline_through20260527.csv"


def load_daily_incidence(path: Path = DAILY_INCIDENCE_PATH) -> pd.DataFrame:
    """Load the daily onset-incidence table used by the SEIR fitting scripts."""
    if not path.exists():
        raise FileNotFoundError(f"Missing daily incidence table: {path}")
    return pd.read_csv(path, parse_dates=["date"])


def load_case_line(path: Path = CASE_LINE_PATH) -> pd.DataFrame:
    """Load the individual case line list used by the branching-process script."""
    if not path.exists():
        raise FileNotFoundError(f"Missing case line list: {path}")
    cases = pd.read_csv(
        path,
        parse_dates=[
            "onset_date",
            "confirmation_date",
            "death_date",
            "disembark_date",
            "transmission_end_date",
        ],
    )
    cases["is_imported_root"] = cases["is_imported_root"].astype(bool)
    return cases.sort_values(["onset_date", "case_id"]).reset_index(drop=True)


def dependency_status() -> tuple[bool, list[str]]:
    """Return (all_available, missing_names) for the jax/numpyro stack."""
    missing = [pkg for pkg in ("jax", "numpyro") if importlib.util.find_spec(pkg) is None]
    return not missing, missing


def maybe_reexec_with_numpyro_python() -> None:
    """Re-exec under $HANTA_PYTHON if jax/numpyro are missing and it is set.

    Optional convenience for setups that keep the jax/numpyro stack in a
    separate interpreter. No-op unless HANTA_PYTHON is set to an existing
    interpreter path.
    """
    ok, _ = dependency_status()
    if ok:
        return
    target = os.environ.get("HANTA_PYTHON")
    if not target:
        return
    target_path = Path(target)
    if target_path.exists() and Path(sys.executable).resolve() != target_path.resolve():
        script_path = str(Path(sys.argv[0]).resolve())
        os.execv(str(target_path), [str(target_path), script_path, *sys.argv[1:]])


def write_status(status: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    status["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")


def lognormal_mu_sigma(mean: float, sd: float) -> tuple[float, float]:
    """Convert a mean/sd pair to LogNormal(mu, sigma) log-scale parameters."""
    sigma2 = math.log(1.0 + sd**2 / mean**2)
    return math.log(mean) - 0.5 * sigma2, math.sqrt(sigma2)


def numeric_summary(name: str, values: np.ndarray) -> dict[str, object]:
    """Median / 95% interval / mean / sd summary row for one posterior parameter."""
    flat = np.asarray(values, dtype=float).reshape(-1)
    return {
        "parameter": name,
        "median": float(np.quantile(flat, 0.5)),
        "q025": float(np.quantile(flat, 0.025)),
        "q975": float(np.quantile(flat, 0.975)),
        "mean": float(np.mean(flat)),
        "sd": float(np.std(flat)),
    }
