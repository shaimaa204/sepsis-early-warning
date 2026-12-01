"""Model training, patient-level splits and threshold choice."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .metrics import normalized_utility

LGB_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 200,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "seed": 42,
}


def split_patients(summary: pd.DataFrame, hospital: str = "A", seed: int = 42,
                   fractions=(0.70, 0.15, 0.15)) -> dict[str, np.ndarray]:
    """Split one hospital's patients into train/val/test, stratified by sepsis.

    Splitting by patient (not by row) matters: hours of the same stay are
    nearly identical, so a row-level split leaks the test patients into training.
    """
    rng = np.random.default_rng(seed)
    pats = summary[summary["hospital"] == hospital]
    out = {"train": [], "val": [], "test": []}
    for _, grp in pats.groupby("septic"):
        ids = rng.permutation(grp.index.to_numpy())
        n_tr = int(round(fractions[0] * len(ids)))
        n_va = int(round(fractions[1] * len(ids)))
        out["train"].extend(ids[:n_tr])
        out["val"].extend(ids[n_tr:n_tr + n_va])
        out["test"].extend(ids[n_tr + n_va:])
    return {k: np.array(sorted(v)) for k, v in out.items()}


def train_lgb(X_tr, y_tr, X_va, y_va, max_rounds: int = 2000) -> lgb.Booster:
    dtr = lgb.Dataset(X_tr, y_tr, free_raw_data=True)
    dva = lgb.Dataset(X_va, y_va, reference=dtr)
    return lgb.train(
        LGB_PARAMS, dtr, num_boost_round=max_rounds, valid_sets=[dva],
        callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
    )


def train_logistic(X_tr, y_tr):
    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        LogisticRegression(max_iter=500, C=0.1),
    )
    model.fit(X_tr, y_tr)
    return model


def choose_threshold(frame: pd.DataFrame, risk_col: str,
                     grid=None) -> tuple[float, pd.DataFrame]:
    """Pick the alert threshold that maximises the challenge utility on
    validation patients. Returns the threshold and the full sweep."""
    if grid is None:
        grid = np.round(np.concatenate([np.arange(0.005, 0.05, 0.0025), np.arange(0.05, 0.31, 0.01)]), 4)
    rows = []
    for t in grid:
        frame["_pred"] = frame[risk_col] >= t
        rows.append({"threshold": t, "utility": normalized_utility(frame, "_pred")})
    frame.drop(columns="_pred", inplace=True)
    sweep = pd.DataFrame(rows)
    best = float(sweep.loc[sweep["utility"].idxmax(), "threshold"])
    return best, sweep
