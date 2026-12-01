"""Hour-by-hour features that use only data available up to that hour.

Every feature at hour t is computed from rows 0..t of the same patient
(forward fill, trailing windows, running counts). tests/test_features.py checks
this by recomputing features on truncated stays.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import LABS, VITALS

WINDOW = 6  # hours for trailing vital-sign statistics
NEVER_MEASURED = 999.0  # "hours since last measurement" before the first one


def _hours_since_measured(measured: pd.Series, hour: pd.Series, pid: pd.Series) -> np.ndarray:
    last = hour.where(measured).groupby(pid, sort=False).ffill()
    out = (hour - last).to_numpy(dtype="float32", copy=True)
    out[np.isnan(out)] = NEVER_MEASURED
    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a float32 feature frame aligned with df (same index).

    df must be sorted by patient and hour, with columns from sepsis.data.
    """
    pid = df["patient_id"]
    hour = df["hour"].astype("float32")
    g = df.groupby(pid, sort=False)
    feats: dict[str, np.ndarray] = {}

    feats["ICULOS"] = df["ICULOS"].to_numpy("float32")
    feats["Age"] = df["Age"].to_numpy("float32")
    feats["Gender"] = df["Gender"].to_numpy("float32")
    feats["HospAdmTime"] = df["HospAdmTime"].to_numpy("float32")
    # Unit1/Unit2 (MICU/SICU) are missing for a third of stays; keep both with NaN.
    feats["Unit1"] = df["Unit1"].to_numpy("float32")

    filled = g[VITALS + LABS].ffill()

    for col in VITALS:
        raw = df[col]
        last = filled[col]
        feats[f"{col}_last"] = last.to_numpy("float32")
        feats[f"{col}_hrs_since"] = _hours_since_measured(raw.notna(), hour, pid)
        roll = raw.groupby(pid, sort=False).rolling(WINDOW, min_periods=1)
        feats[f"{col}_mean{WINDOW}h"] = roll.mean().to_numpy("float32")
        feats[f"{col}_min{WINDOW}h"] = roll.min().to_numpy("float32")
        feats[f"{col}_max{WINDOW}h"] = roll.max().to_numpy("float32")
        feats[f"{col}_std{WINDOW}h"] = roll.std().to_numpy("float32")
        prev = last.groupby(pid, sort=False).shift(WINDOW)
        feats[f"{col}_delta{WINDOW}h"] = (last - prev).to_numpy("float32")
        # Change from the patient's first recorded value. transform("first")
        # returns that value on every row, including rows before it was
        # measured, but there `last` is NaN so the difference is NaN too.
        first = last.groupby(pid, sort=False).transform("first")
        feats[f"{col}_from_first"] = (last - first).to_numpy("float32")

    for col in LABS:
        measured = df[col].notna()
        feats[f"{col}_last"] = filled[col].to_numpy("float32")
        feats[f"{col}_hrs_since"] = _hours_since_measured(measured, hour, pid)
        feats[f"{col}_n_tests"] = measured.groupby(pid, sort=False).cumsum().to_numpy("float32")

    f = pd.DataFrame(feats, index=df.index)

    # Clinically motivated combinations of the latest values.
    f["shock_index"] = f["HR_last"] / f["SBP_last"]
    f["bun_creatinine"] = f["BUN_last"] / f["Creatinine_last"]
    f["pulse_pressure"] = f["SBP_last"] - f["DBP_last"]
    f["sirs"] = sirs_score(f)
    f["qsofa_partial"] = qsofa_partial(f)
    f["labs_ordered_last24h"] = _labs_ordered_recent(df, pid, 24)
    return f.astype("float32")


def _labs_ordered_recent(df: pd.DataFrame, pid: pd.Series, hours: int) -> np.ndarray:
    any_lab = df[LABS].notna().any(axis=1).astype("float32")
    return any_lab.groupby(pid, sort=False).rolling(hours, min_periods=1).sum().to_numpy("float32")


def sirs_score(f: pd.DataFrame) -> pd.Series:
    """SIRS criteria met (0-4) from the latest values. Missing counts as not met."""
    temp = (f["Temp_last"] > 38) | (f["Temp_last"] < 36)
    hr = f["HR_last"] > 90
    resp = (f["Resp_last"] > 20) | (f["PaCO2_last"] < 32)
    wbc = (f["WBC_last"] > 12) | (f["WBC_last"] < 4)
    return (temp.astype(int) + hr + resp + wbc).astype("float32")


def qsofa_partial(f: pd.DataFrame) -> pd.Series:
    """qSOFA without the mental-status item (GCS is not in this dataset): 0-2."""
    return ((f["Resp_last"] >= 22).astype(int) + (f["SBP_last"] <= 100)).astype("float32")
